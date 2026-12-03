"""Run a policy in the 2D env and summarise how it did (used by train.py and evaluate.py)."""
from __future__ import annotations

import numpy as np

from signpark_learning.env import MAX_LEVEL, ParkingEnv

# (geometry, sign class) cases to test
CASES = [('perpendicular', 'head_in'), ('perpendicular', 'back_in'), ('parallel', 'parallel'), ('angled', 'angled')]


def load_policy(path):
    """Load a trained model. SB3 wants an env to rebuild the HER buffer, so we hand it a dummy one."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    return SAC.load(path, env=DummyVecEnv([lambda: ParkingEnv(seed=0)]), device='cpu')


def run_episode(policy, env: ParkingEnv, options=None, deterministic=True, record=False):
    """policy: an SB3 model (anything with .predict) or a plain function obs -> action."""
    obs, _ = env.reset(options=options)
    traj = [(env.sim.state.x, env.sim.state.y, env.sim.state.yaw)] if record else None
    while True:
        if hasattr(policy, 'predict'):
            action, _ = policy.predict(obs, deterministic=deterministic)
        else:
            action = policy(obs)
        obs, _, terminated, truncated, info = env.step(action)
        if record:
            traj.append((env.sim.state.x, env.sim.state.y, env.sim.state.yaw))
        if terminated or truncated:
            st = info['episode_stats']
            if record:
                st['trajectory'] = np.array(traj)
                st['episode'] = env.sim.ep
            return st


def evaluate(policy, n_per_case=20, level=MAX_LEVEL, seed=12345, cases=CASES, env_kwargs=None, record=False):
    """Deterministic runs on fixed seeds, so checkpoints can be compared. A collision ends the
    episode and counts as a failure, as it would in Gazebo."""
    kw = dict(env_kwargs or {})
    kw.setdefault('terminate_on_collision', True)
    env = ParkingEnv(level=level, seed=seed, **kw)
    out = []
    for geom, cls in cases:
        for _ in range(n_per_case):
            st = run_episode(policy, env, options={'geometry': geom, 'sign_class': cls, 'level': level},
                             record=record)
            out.append(st)
    return out


def summarize(stats):
    """{case: dict(success, collision, pos_err, yaw_err, gear_changes, time_s, n)} plus 'all'."""
    def agg(rows):
        ok = [r for r in rows if r['success']]
        return dict(
            n=len(rows),
            success=float(np.mean([r['success'] for r in rows])) if rows else 0.0,
            collision=float(np.mean([r['collisions'] > 0 for r in rows])) if rows else 0.0,
            pos_err=float(np.median([r['pos_err'] for r in ok])) if ok else float('nan'),
            yaw_err=float(np.median([r['yaw_err'] for r in ok])) if ok else float('nan'),
            gear_changes=float(np.mean([r['gear_changes'] for r in ok])) if ok else float('nan'),
            time_s=float(np.mean([r['time_s'] for r in ok])) if ok else float('nan'),
        )
    res = {}
    for geom, cls in CASES:
        rows = [r for r in stats if r['geometry'] == geom and r['sign_class'] == cls]
        if rows:
            res[cls] = agg(rows)
    res['all'] = agg(stats)
    return res


def format_summary(summary, title=''):
    lines = [title] if title else []
    lines.append(f'{"case":<11} {"n":>4} {"success":>8} {"collide":>8} {"pos_err":>8} {"yaw_err":>8} '
                 f'{"gears":>6} {"time":>6}')
    for k, v in summary.items():
        lines.append(f'{k:<11} {v["n"]:>4} {v["success"] * 100:7.1f}% {v["collision"] * 100:7.1f}% '
                     f'{v["pos_err"]:7.3f}m {v["yaw_err"]:7.2f}° {v["gear_changes"]:6.1f} {v["time_s"]:5.1f}s')
    return '\n'.join(lines)
