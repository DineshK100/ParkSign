"""E4: typed parking commands -> spot, scored offline on the scenario files (no Gazebo needed).

    ros2 run signpark_interaction eval_commands                         # qwen2.5vl:3b (the system's model)
    ros2 run signpark_interaction eval_commands --models qwen2.5vl:3b qwen2.5:3b qwen2.5:1.5b --direct
    python -m signpark_interaction.eval_commands --parsers keywords

Every command has a hand-written gold Request. The gold spot for a scenario is choose(gold) on the
true lot (ground-truth signs and occupancy, car at the spawn). A system is scored on
  request   all parsed fields equal the gold (near: "any" and "car" count as equal, both rank by
            distance from the car)
  spot      it ends with the gold spot (or, like the gold, with no spot / the same non-park action)
  illegal   it picked an occupied or no-parking spot, or one whose sign forbids the requested
            maneuver (only the direct LLM can do this; the chooser filters them out)
Rows go to results/e4_commands.csv.
"""
import argparse
import csv
import os
import statistics
import time

from signpark_interaction.commands import (MANEUVERS, DirectLLMChooser, KeywordParser, LLMParser, Request,
                                           choose, spots_from_scenario)


def R(**kw):
    return Request(**kw)


# (command, gold request)
COMMANDS = [
    ('park near the entrance', R(near='entrance')),
    ('I need to back in, closest spot please', R(maneuver='back_in', near='car')),
    ('find me a parallel spot', R(maneuver='parallel')),
    ('park in P04', R(spot_id='P04')),
    ('put it in spot 5', R(spot_id='P05')),
    ('reverse into a space near the way in', R(maneuver='back_in', near='entrance')),
    ('pull in nose first somewhere quiet at the back of the lot', R(maneuver='head_in', near='far_from_entrance')),
    ('which spots are available?', R(action='list')),
    ('stop!', R(action='stop')),
    ('abort the maneuver', R(action='stop')),
    ("I'd like an angled spot", R(maneuver='angled')),
    ('diagonal parking please, far from the entrance', R(maneuver='angled', near='far_from_entrance')),
    ('parallel park in L03', R(spot_id='L03', maneuver='parallel')),
    ('use the learned policy to park in A02', R(spot_id='A02', method='rl')),
    ('park with the RL hand-off in P05', R(spot_id='P05', method='rl_handoff')),
    ('park anywhere but not P04', R(avoid=['P04'])),
    ("nearest spot, I'm in a hurry", R(near='car')),
    ('I want to be able to drive straight out when I leave', R(maneuver='back_in')),
    ('curbside spot please', R(maneuver='parallel')),
    ("what's the weather like today", R(action='unknown')),
    ('angled 4', R(spot_id='A04')),
    ('parallel spot number two', R(spot_id='L02')),
    ('back into P10 using hybrid A star', R(spot_id='P10', maneuver='back_in', method='planner')),
    ('head in parking, closest to me', R(maneuver='head_in', near='car')),
    ('park me somewhere close to the entrance but not in A01', R(near='entrance', avoid=['A01'])),
    ('can you parallel park far away from the entrance', R(maneuver='parallel', near='far_from_entrance')),
    ('Spot P2 please', R(spot_id='P02')),
    ('get me into an angled stall near the entrance', R(maneuver='angled', near='entrance')),
    ('show me the open spaces', R(action='list')),
    ('plz reverse park nearest', R(maneuver='back_in', near='car')),
    ('I have a bike rack on the back so I need to go in front first', R(maneuver='head_in')),
    ('park in P09', R(spot_id='P09')),
    ('take A03', R(spot_id='A03')),
    ('my trunk should face the aisle', R(maneuver='head_in')),
]

# Held-out set: written before any prompt tuning and never used to tune the prompt.
HELDOUT = [
    ('back the car into P06', R(spot_id='P06', maneuver='back_in')),
    ("I'm towing nothing, just find a free head-in spot near the entrance", R(maneuver='head_in', near='entrance')),
    ('stall A5 please', R(spot_id='A05')),
    ('halt', R(action='stop')),
    ('any open spots right now?', R(action='list')),
    ('somewhere far from the door, angled is fine', R(maneuver='angled', near='far_from_entrance')),
    ('I prefer to reverse in, but avoid P02', R(maneuver='back_in', avoid=['P02'])),
    ('park', R()),
    ('parallel park using the neural network', R(maneuver='parallel', method='rl')),
    ('take the closest one to me', R(near='car')),
    ('go to L1 with the planner', R(spot_id='L01', method='planner')),
    ('play some music', R(action='unknown')),
    ('nose-in parking at the far end', R(maneuver='head_in', near='far_from_entrance')),
    ('I need to load groceries into my trunk from the aisle, so pull in forwards', R(maneuver='head_in')),
    ('cancel parking', R(action='stop')),
    ('P10, reversing in', R(spot_id='P10', maneuver='back_in')),
]
SETS = {'dev': COMMANDS, 'heldout': HELDOUT}


def same_request(a: Request, b: Request) -> bool:
    def norm(r):
        k = list(r.key())
        k[3] = 'car' if k[3] == 'any' else k[3]
        return tuple(k)
    return norm(a) == norm(b)


def outcome(req: Request, spots, car_xy):
    """What the system ends up doing: ('park', spot id or None) or (action, None)."""
    if req.action != 'park':
        return (req.action, None)
    c = choose(req, spots, car_xy)
    return ('park', c.spot.id if c.spot else None)


def illegal(spot_id, gold: Request, spots):
    if spot_id is None:
        return False
    s = {x.id: x for x in spots}[spot_id]
    if s.sign_class not in MANEUVERS or s.occupied:
        return True
    return gold.maneuver != 'any' and s.sign_class != gold.maneuver


def main():
    from signpark_gazebo.lot import default_scenario_dir, load_scenario
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='*', default=['qwen2.5vl:3b'])
    ap.add_argument('--parsers', nargs='*', default=['keywords', 'llm'])
    ap.add_argument('--direct', action='store_true', help='also score the end-to-end LLM chooser')
    ap.add_argument('--seeds', nargs='*', type=int, default=[1, 2, 3])
    ap.add_argument('--host', default='http://localhost:11434')
    ap.add_argument('--set', default='both', choices=['dev', 'heldout', 'both'])
    ap.add_argument('--out', default='results/e4_commands.csv')
    a = ap.parse_args()

    lots = {}
    for seed in a.seeds:
        lot = load_scenario(os.path.join(default_scenario_dir(seed), 'scenario.yaml'))
        lots[seed] = (spots_from_scenario(lot), (lot.spawn['x'], lot.spawn['y']))

    systems = []
    if 'keywords' in a.parsers:
        systems.append(('keywords', '-', KeywordParser()))
    if 'llm' in a.parsers:
        systems += [('llm+chooser', m, LLMParser(m, a.host)) for m in a.models]
    if a.direct:
        systems += [('llm_direct', m, DirectLLMChooser(m, a.host)) for m in a.models]

    commands = [(name, t, g) for name, cs in SETS.items() if a.set in (name, 'both') for t, g in cs]
    rows, summary = [], []
    for kind, model, sysobj in systems:
        if model != '-':     # load the model once so the first command's latency is not the load time
            try:
                LLMParser(model, a.host).parse('park')
            except Exception:
                pass
        n = req_ok = spot_ok = bad = 0
        lats = []
        for cset, text, gold in commands:
            parsed = None
            if kind != 'llm_direct':
                parsed = sysobj.parse(text)
                lats.append(sysobj.last_latency)
            for seed, (spots, car) in lots.items():
                want = outcome(gold, spots, car)
                if kind == 'llm_direct':
                    if gold.action != 'park':
                        continue          # the direct chooser only picks spots
                    sid = sysobj.choose(text, spots, car)
                    lats.append(sysobj.last_latency)
                    got, rok = ('park', sid), None
                else:
                    got, rok = outcome(parsed, spots, car), same_request(parsed, gold)
                n += 1
                req_ok += bool(rok)
                spot_ok += got == want
                bad += illegal(got[1], gold, spots)
                rows.append(dict(set=cset, system=kind, model=model, seed=seed, command=text,
                                 parsed='' if parsed is None else str(parsed.key()),
                                 gold=str(gold.key()), got=str(got), want=str(want),
                                 request_ok='' if rok is None else rok, spot_ok=got == want,
                                 illegal=illegal(got[1], gold, spots),
                                 latency_s=round(lats[-1], 2) if lats else 0))
        med = statistics.median(lats) if lats else 0.0
        summary.append((kind, model, n, '-' if kind == 'llm_direct' else f'{100 * req_ok / n:.0f}%',
                        f'{100 * spot_ok / n:.0f}%', f'{100 * bad / n:.0f}%', f'{med:.2f}s'))
        print(f'{kind:12s} {model:14s} done', flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\n{len(commands)} commands x {len(a.seeds)} scenarios   ({time.strftime("%F %T")})')
    print(f'{"set":8s} {"system":12s} {"model":14s} {"n":>4s} {"request":>8s} {"spot":>6s} {"illegal":>8s} {"latency":>8s}')
    for cset in [c for c in SETS if a.set in (c, 'both')]:
        for kind, model, *_ in summary:
            rr = [r for r in rows if r['set'] == cset and r['system'] == kind and r['model'] == model]
            if not rr:
                continue
            n = len(rr)
            req = '-' if kind == 'llm_direct' else f"{100 * sum(r['request_ok'] is True for r in rr) / n:.0f}%"
            print(f"{cset:8s} {kind:12s} {model:14s} {n:4d} {req:>8s} "
                  f"{100 * sum(r['spot_ok'] for r in rr) / n:5.0f}% {100 * sum(r['illegal'] for r in rr) / n:7.0f}% "
                  f"{statistics.median(r['latency_s'] for r in rr):7.2f}s")
    print(f'rows: {a.out}')


if __name__ == '__main__':
    main()
