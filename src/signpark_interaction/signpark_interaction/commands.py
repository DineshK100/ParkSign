"""Typed parking commands -> a spot (pure Python; used by the chat UI, the CLI and E4, tested without ROS).

Two stages, so that the language model never has to do the geometry:
  1. parse:  free text -> a structured Request (what the driver wants), by
             LLMParser      a local Ollama model with a JSON-schema constrained answer, or
             KeywordParser  a regex baseline (no model)
  2. choose: Request + the lot map -> one legal spot (deterministic): parkable sign, not occupied,
             the requested maneuver, ranked by the requested distance criterion.
DirectLLMChooser is the end-to-end alternative (the model sees the spot table and names the spot);
it is only used as a comparison in E4.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field

MANEUVERS = ('head_in', 'back_in', 'parallel', 'angled')
GEOMETRY_OF = {'head_in': 'perpendicular', 'back_in': 'perpendicular', 'parallel': 'parallel', 'angled': 'angled'}
NICE = {'head_in': 'head-in', 'back_in': 'back-in', 'parallel': 'parallel', 'angled': 'angled',
        'no_parking': 'no parking', 'unknown': 'unread sign'}


@dataclass
class SpotView:
    """What the chooser needs to know about one spot (from LotState or a scenario file)."""
    id: str
    geometry: str               # perpendicular | parallel | angled
    sign_class: str             # head_in | back_in | parallel | angled | no_parking | unknown
    occupied: bool
    occupancy_known: bool = True
    x: float = 0.0
    y: float = 0.0
    dist_to_entrance: float = 0.0


@dataclass
class Request:
    action: str = 'park'        # park | list | stop | unknown
    spot_id: str | None = None  # an explicit spot ("P05")
    maneuver: str = 'any'       # head_in | back_in | parallel | angled | any
    near: str = 'any'           # entrance | car | far_from_entrance | any
    method: str = 'default'     # planner | rl | rl_handoff | default
    avoid: list = field(default_factory=list)   # spot ids the driver ruled out

    def key(self):
        return (self.action, self.spot_id, self.maneuver, self.near, self.method, tuple(sorted(self.avoid)))


@dataclass
class Choice:
    spot: SpotView | None
    message: str                # shown to the driver
    candidates: list            # legal spots in ranked order


# ---------------------------------------------------------------------------------------------- choose
def legal_spots(spots):
    """Spots the car may park in: a read, parkable sign, seen by the lidar and not occupied.
    A spot the lidar has not seen yet is never assumed free (drive the aisle first)."""
    return [s for s in spots if s.sign_class in MANEUVERS and s.occupancy_known and not s.occupied]


def _unseen_note(spots):
    n = sum(1 for s in spots if not s.occupancy_known)
    return f' ({n} spot{"s" if n != 1 else ""} not seen by the lidar yet: drive down the aisle first.)' if n else ''


def _why_not(s: SpotView, maneuver: str) -> str | None:
    if s.sign_class == 'no_parking':
        return f'{s.id} is marked NO PARKING'
    if s.sign_class not in MANEUVERS:
        return f'the sign at {s.id} has not been read yet'
    if not s.occupancy_known:
        return f'{s.id} has not been seen by the lidar yet'
    if s.occupied:
        return f'{s.id} is occupied'
    if maneuver != 'any' and s.sign_class != maneuver:
        return f'{s.id} is {NICE[s.sign_class]} only, not {NICE[maneuver]}'
    return None


def choose(req: Request, spots, car_xy=None, entrance_xy=None) -> Choice:
    by_id = {s.id: s for s in spots}
    legal = legal_spots(spots)
    if req.action == 'list':
        return Choice(None, 'free legal spots: ' + (', '.join(f'{s.id} ({NICE[s.sign_class]})' for s in legal) or 'none')
                      + _unseen_note(spots), legal)
    if req.action != 'park':
        return Choice(None, 'I did not understand that as a parking request.', [])

    if req.spot_id:
        s = by_id.get(req.spot_id.upper())
        if s is None:
            return Choice(None, f'there is no spot {req.spot_id}.', [])
        why = _why_not(s, req.maneuver)
        if why is None:
            return Choice(s, f'{s.id}: {NICE[s.sign_class]}, free.', [s])
        alt = choose(Request(maneuver=req.maneuver, near='car' if car_xy else 'entrance'), spots, car_xy, entrance_xy)
        tail = f' Nearest alternative: {alt.spot.id} ({NICE[alt.spot.sign_class]}).' if alt.spot else ''
        return Choice(None, f'cannot park there: {why}.{tail}', alt.candidates)

    cands = [s for s in legal if (req.maneuver == 'any' or s.sign_class == req.maneuver)
             and s.id not in {a.upper() for a in req.avoid}]
    if not cands:
        what = NICE.get(req.maneuver, req.maneuver) + ' ' if req.maneuver != 'any' else ''
        others = ', '.join(f'{s.id} ({NICE[s.sign_class]})' for s in legal[:6])
        return Choice(None, f'no free {what}spot.' + (f' Free legal spots: {others}.' if others else '')
                      + _unseen_note(spots), [])

    def d_car(s):
        return math.hypot(s.x - car_xy[0], s.y - car_xy[1]) if car_xy else s.dist_to_entrance

    rank = {'entrance': lambda s: s.dist_to_entrance,
            'far_from_entrance': lambda s: -s.dist_to_entrance,
            'car': d_car, 'any': d_car}[req.near]
    cands.sort(key=lambda s: (rank(s), s.id))
    s = cands[0]
    crit = {'entrance': f'{s.dist_to_entrance:.0f} m from the entrance',
            'far_from_entrance': f'farthest from the entrance ({s.dist_to_entrance:.0f} m)'}.get(
        req.near, f'{d_car(s):.0f} m from the car' if car_xy else f'{s.dist_to_entrance:.0f} m from the entrance')
    return Choice(s, f'{s.id}: {NICE[s.sign_class]}, free, {crit}.', cands)


# ---------------------------------------------------------------------------------------------- parse
SCHEMA = {
    'type': 'object',
    'properties': {
        'action': {'type': 'string', 'enum': ['park', 'list', 'stop', 'unknown']},
        'spot_id': {'type': ['string', 'null']},
        'maneuver': {'type': 'string', 'enum': list(MANEUVERS) + ['any']},
        'near': {'type': 'string', 'enum': ['entrance', 'car', 'far_from_entrance', 'any']},
        'method': {'type': 'string', 'enum': ['planner', 'rl', 'rl_handoff', 'default']},
        'avoid': {'type': 'array', 'items': {'type': 'string'}},
    },
    'required': ['action', 'spot_id', 'maneuver', 'near', 'method', 'avoid'],
}

SYSTEM = """You turn a driver's typed request to a self-parking car into JSON. You only record what \
the driver actually said; a separate program picks the spot. Every field has a default, and a field \
keeps its default unless the driver's words clearly ask for something else:
- action (default "park"): "park" for any request to park or go to a spot; "list" only if the driver \
asks which spots are free/available/open without asking to park; "stop" for stop, cancel, abort, \
halt; "unknown" if it is not about parking at all.
- spot_id (default null): only if the driver names one specific spot. Normalise it to the lot's ids: \
P01-P10 (perpendicular), L01-L03 (parallel / curb), A01-A05 (angled), e.g. "spot 5" or "P5" -> \
"P05", "parallel spot 2" or "L2" -> "L02", "angled 3" or "stall A3" -> "A03". Never invent a spot \
id: "a parallel spot" or "an angled spot" has spot_id null.
- maneuver (default "any"): "back_in" (back in, reverse in, nose out, rear first, or wanting to drive \
straight out later), "head_in" (pull in, nose in, forwards, front first, or wanting the trunk/rear \
toward the aisle), "parallel" (parallel, along the curb, curbside), "angled" (angled, diagonal). \
"near the entrance" says nothing about the maneuver.
- near (default "any"): "entrance" (near the entrance / door / way in), "car" (closest or nearest to \
me, nearest spot, quickest), "far_from_entrance" (far away, far end, back of the lot, quiet).
- method (default "default"): "rl" only if the driver asks for the learned / RL / neural-network \
policy; "rl_handoff" only for a hand-off; "planner" only if the driver asks for the planner / \
Hybrid-A* / A star.
- avoid (default []): spot ids the driver rules out ("not P04", "avoid L01").
Reply with the JSON only."""

EXAMPLES = [
    ('find a spot by the exit sign, I want to reverse in',
     dict(action='park', spot_id=None, maneuver='back_in', near='any', method='default', avoid=[])),
    ('L3 please', dict(action='park', spot_id='L03', maneuver='any', near='any', method='default', avoid=[])),
    ('let the RL policy park us in an open diagonal spot, just not A02',
     dict(action='park', spot_id=None, maneuver='angled', near='any', method='rl', avoid=['A02'])),
    ('are there any spaces left?', dict(action='list', spot_id=None, maneuver='any', near='any', method='default', avoid=[])),
]


def _request_from(d: dict) -> Request:
    r = Request()
    r.action = d.get('action') if d.get('action') in ('park', 'list', 'stop', 'unknown') else 'unknown'
    sid = d.get('spot_id')
    r.spot_id = normalise_spot_id(sid) if isinstance(sid, str) and sid.strip() and sid.lower() != 'null' else None
    r.maneuver = d.get('maneuver') if d.get('maneuver') in MANEUVERS else 'any'
    r.near = d.get('near') if d.get('near') in ('entrance', 'car', 'far_from_entrance') else 'any'
    r.method = d.get('method') if d.get('method') in ('planner', 'rl', 'rl_handoff') else 'default'
    r.avoid = [normalise_spot_id(a) or a for a in d.get('avoid') or [] if isinstance(a, str)]
    return r


def normalise_spot_id(text: str) -> str | None:
    m = re.fullmatch(r'\s*([PLA])\s*-?\s*0*(\d{1,2})\s*', text, re.I)
    return f'{m.group(1).upper()}{int(m.group(2)):02d}' if m else None


def _ollama(host, model, messages, fmt, timeout, temperature=0.0, keep_alive='30m'):
    body = json.dumps({'model': model, 'messages': messages, 'stream': False, 'format': fmt,
                       'keep_alive': keep_alive, 'options': {'temperature': temperature}}).encode()
    req = urllib.request.Request(host.rstrip('/') + '/api/chat', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.load(f)['message']['content']


class LLMParser:
    name = 'llm'

    def __init__(self, model='qwen2.5vl:3b', host='http://localhost:11434', timeout=120.0, keep_alive='30m'):
        """keep_alive: how long Ollama keeps the model loaded after an answer (Ollama's format)."""
        self.model, self.host, self.timeout, self.keep_alive = model, host, timeout, keep_alive
        self.last_latency = 0.0
        self.last_raw = ''

    def messages(self, text):
        msgs = [{'role': 'system', 'content': SYSTEM}]
        for q, a in EXAMPLES:
            msgs += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': json.dumps(a)}]
        return msgs + [{'role': 'user', 'content': text}]

    def parse(self, text: str) -> Request:
        t0 = time.time()
        try:
            self.last_raw = _ollama(self.host, self.model, self.messages(text), SCHEMA, self.timeout,
                                    keep_alive=self.keep_alive)
            d = json.loads(self.last_raw)
        except Exception as e:     # network / JSON errors -> unknown, never a guessed spot
            self.last_raw = f'error: {e}'
            d = {}
        self.last_latency = time.time() - t0
        return _request_from(d)


class KeywordParser:
    """Regex baseline: what a hand-written command grammar gets without a language model."""
    name = 'keywords'
    last_latency = 0.0

    def parse(self, text: str) -> Request:
        t = text.lower()
        r = Request()
        if re.search(r'\b(stop|cancel|abort|halt)\b', t):
            r.action = 'stop'
            return r
        if re.search(r'\b(free|available|open|list)\b', t) and not re.search(r'\bpark\b', t):
            r.action = 'list'
            return r
        if not re.search(r'\b(park|spot|space|put|leave|stall|pull|back|reverse)\b', t):
            r.action = 'unknown'
            return r
        m = re.search(r'\b([pla])\s*-?\s*0*(\d{1,2})\b', t)
        if m:
            r.spot_id = f'{m.group(1).upper()}{int(m.group(2)):02d}'
        if re.search(r'back(ing)?[\s-]*in|reverse|nose out|rear first', t):
            r.maneuver = 'back_in'
        elif re.search(r'head[\s-]*in|pull in|nose in|forward|front first', t):
            r.maneuver = 'head_in'
        elif 'parallel' in t or 'curb' in t:
            r.maneuver = 'parallel'
        elif re.search(r'angled|diagonal', t):
            r.maneuver = 'angled'
        if 'entrance' in t:
            r.near = 'far_from_entrance' if re.search(r'far|away from', t) else 'entrance'
        elif re.search(r'closest|nearest|near me|quick', t):
            r.near = 'car'
        if re.search(r'hand[\s-]*off', t):
            r.method = 'rl_handoff'
        elif re.search(r'\brl\b|learned|neural|policy', t):
            r.method = 'rl'
        elif re.search(r'planner|a\s*\*|a-star|hybrid', t):
            r.method = 'planner'
        r.avoid = [f'{a.upper()}{int(b):02d}' for a, b in re.findall(r'not\s+([pla])\s*0*(\d{1,2})', t)]
        if r.spot_id in r.avoid:
            r.spot_id = None
        return r


class DirectLLMChooser:
    """End-to-end baseline for E4: the model sees the spot table and names the spot itself."""
    name = 'llm_direct'

    def __init__(self, model='qwen2.5vl:3b', host='http://localhost:11434', timeout=120.0):
        self.model, self.host, self.timeout = model, host, timeout
        self.last_latency = 0.0

    def choose(self, text, spots, car_xy=None):
        rows = '\n'.join(
            f'{s.id}: {s.geometry}, sign {NICE.get(s.sign_class, s.sign_class)}, '
            f'{"occupied" if s.occupied else "free"}, {s.dist_to_entrance:.0f} m from the entrance'
            + (f', {math.hypot(s.x - car_xy[0], s.y - car_xy[1]):.0f} m from the car' if car_xy else '')
            for s in spots)
        ids = [s.id for s in spots]
        schema = {'type': 'object', 'properties': {'spot_id': {'type': 'string', 'enum': ids + ['none']}},
                  'required': ['spot_id']}
        prompt = (f'Parking lot:\n{rows}\n\nRules: only park in a free spot whose sign allows parking; the sign '
                  f'decides the maneuver (a back-in spot must be backed into). Driver: "{text}"\n'
                  'Which spot should the car park in? Answer {"spot_id": "<id>"}, or {"spot_id": "none"} only if no '
                  'free legal spot fits the request. JSON only.')
        t0 = time.time()
        try:
            d = json.loads(_ollama(self.host, self.model, [{'role': 'user', 'content': prompt}], schema, self.timeout))
            sid = d.get('spot_id')
        except Exception:
            sid = None
        self.last_latency = time.time() - t0
        return sid if sid in ids else None


def spots_from_scenario(lot) -> list:
    """SpotViews from a signpark_gazebo Lot (ground-truth signs and occupancy)."""
    return [SpotView(s.id, s.geometry, s.sign_class, bool(s.occupied), True, s.cx, s.cy,
                     float(lot.dist_to_entrance(s))) for s in lot.spots]


def spots_from_msg(msg) -> list:
    """SpotViews from a signpark_msgs/LotState."""
    return [SpotView(s.id, s.geometry, s.sign_class, bool(s.occupied), bool(s.occupancy_known),
                     s.center.x, s.center.y, float(s.dist_to_entrance)) for s in msg.spots]


def request_dict(r: Request) -> dict:
    return asdict(r)
