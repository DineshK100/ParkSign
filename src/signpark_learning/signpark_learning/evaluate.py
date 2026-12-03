"""Evaluate a trained policy in the 2D environment and plot trajectories.

    ros2 run signpark_learning evaluate src/signpark_learning/policies/her_v7/final.zip
    ros2 run signpark_learning evaluate <model.zip> --level 1 --episodes 50 --plot results/rl_eval.png
    ros2 run signpark_learning evaluate --random --episodes 5 --plot /tmp/random.png   # random actions
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from signpark_learning.env import MAX_LEVEL
from signpark_learning.evaluation import CASES, evaluate, format_summary, load_policy, summarize


def plot(stats, path, max_per_case=4):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    from signpark_description.car import load_car
    from signpark_gazebo.collision import car_polygon, rect_corners
    car = load_car()
    rows = []
    for geom, cls in CASES:
        rows.append([s for s in stats if s['sign_class'] == cls][:max_per_case])
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(4.2 * ncol, 3.6 * len(rows)), squeeze=False)
    for i, row in enumerate(rows):
        for j in range(ncol):
            ax = axes[i][j]
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            if j >= len(row):
                ax.axis('off')
                continue
            st = row[j]
            ep, tr = st['episode'], st['trajectory']
            for (cx, cy, yaw, sx, sy, kind) in ep.obs_set.rects:
                col = {'car': '#8a8f98', 'wall': '#5b4a3a', 'curb': '#c9b36b', 'post': '#222'}.get(kind, '#999')
                ax.add_patch(Polygon(rect_corners(cx, cy, yaw, sx, sy), closed=True, color=col, lw=0))
            sp = ep.spot
            ax.add_patch(Polygon(np.array(sp.corners()), closed=True, fill=False, ec='#2a7', lw=1.2, ls='--'))
            ax.add_patch(Polygon(car_polygon(car, *ep.goal), closed=True, fill=False, ec='#2a7', lw=1.5))
            for k in range(0, len(tr), 15):
                ax.add_patch(Polygon(car_polygon(car, *tr[k]), closed=True, fill=False, ec='#c33', lw=0.5,
                                     alpha=0.5))
            ax.add_patch(Polygon(car_polygon(car, *tr[-1]), closed=True, fill=False, ec='#c33', lw=1.5))
            ax.plot(tr[:, 0], tr[:, 1], color='#c33', lw=1)
            cxm, cym = sp.cx, sp.cy
            ax.set_xlim(cxm - 13, cxm + 13)
            ax.set_ylim(cym - 11, cym + 7) if sp.geometry != 'parallel' else ax.set_ylim(cym - 5, cym + 10)
            res = 'OK' if st['success'] else ('COLLISION' if st['collisions'] else 'fail')
            ax.set_title(f'{st["spot_id"]} {st["sign_class"]}: {res}\n'
                         f'{st["pos_err"]:.2f} m, {st["yaw_err"]:.1f}°, {st["gear_changes"]} gears, '
                         f'{st["time_s"]:.0f} s', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f'plot: {path}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model', nargs='?', help='SB3 .zip (SAC)')
    ap.add_argument('--random', action='store_true', help='random actions instead of a model')
    ap.add_argument('--level', type=int, default=MAX_LEVEL)
    ap.add_argument('--episodes', type=int, default=25, help='per case')
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--no-randomize', action='store_true')
    ap.add_argument('--plot', default='', help='save a trajectory plot (PNG)')
    a = ap.parse_args(argv)
    if not a.model and not a.random:
        ap.error('give a model path or --random')
    from signpark_learning.sim import SimConfig
    if a.random:
        rng = np.random.default_rng(a.seed)
        policy = lambda obs: rng.uniform(-1, 1, 2)  # noqa: E731
    else:
        policy = load_policy(a.model)
    stats = evaluate(policy, n_per_case=a.episodes, level=a.level, seed=a.seed,
                     env_kwargs=dict(cfg=SimConfig(randomize=not a.no_randomize)), record=bool(a.plot))
    print(format_summary(summarize(stats), f'level {a.level}, {a.episodes} episodes per case'))
    if a.plot:
        plot(stats, a.plot)


if __name__ == '__main__':
    main()
