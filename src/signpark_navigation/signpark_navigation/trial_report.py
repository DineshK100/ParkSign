"""Summarize results/park_trials.csv (E2: parking accuracy, E3: sign-aware vs. sign-blind).

    ros2 run signpark_navigation trial_report                       # all rows
    ros2 run signpark_navigation trial_report --since "2026-11-27"  # only newer trials

Rows whose message says the planner/server was not running are skipped (setup errors, not trials).
"""
import argparse
import csv
import os
import statistics as st
from collections import defaultdict

SETUP_ERRORS = ('not available', 'no odometry', 'has not been read yet')


def load(path, since=''):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r['time'] >= since]
    return [r for r in rows if not any(e in r['message'] for e in SETUP_ERRORS)]


def summarize(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = []
    for k in sorted(groups):
        g = groups[k]
        ok = [r for r in g if r['success'] == 'True']
        comp = [r for r in g if r['sign_compliant'] == 'True']
        # correct behaviour: refuse a "no parking" spot, otherwise park in the orientation the sign requires
        both = [r for r in g if r['sign_compliant'] == 'True' and
                (r['success'] == 'True' or r['message'].startswith('refused'))]
        med = lambda c, rs=ok: f"{st.median(float(r[c]) for r in rs):.2f}" if rs else '-'
        out.append([*k, len(g), f'{len(ok) / len(g):.0%}', f'{len(comp) / len(g):.0%}', f'{len(both) / len(g):.0%}',
                    med('pos_err_m'), med('heading_err_deg'), med('direction_changes'), med('duration_s'),
                    sum(r['collision'] == 'True' for r in g)])
    return out


def table(header, rows):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: '  '.join(str(x).ljust(n) for x, n in zip(r, w))
    print(line(header))
    print('  '.join('-' * n for n in w))
    for r in rows:
        print(line(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', default='results/park_trials.csv')
    ap.add_argument('--since', default='', help='only rows with time >= this (e.g. "2026-11-27 10:00")')
    a = ap.parse_args()
    if not os.path.exists(a.csv):
        ap.error(f'{a.csv} not found')
    rows = load(a.csv, a.since)
    if not rows:
        ap.error('no trials')
    stats = ['trials', 'parked', 'sign-compliant', 'correct', 'pos_err_m*', 'yaw_err_deg*',
             'dir_changes*', 'time_s*', 'collisions']
    print(f'{len(rows)} trials from {a.csv}   (* = median over parked trials)')
    print('correct = parked in the orientation the sign requires, or refused a "no parking" spot\n')
    print('By sign class and mode (E2 / E3):')
    table(['method', 'true_sign', 'sign_blind', *stats],
          summarize(rows, lambda r: (r['method'], r['true_sign'], r['ignore_sign'])))
    print('\nOverall, sign-aware vs. sign-blind (E3):')
    table(['method', 'sign_blind', *stats], summarize(rows, lambda r: (r['method'], r['ignore_sign'])))


if __name__ == '__main__':
    main()
