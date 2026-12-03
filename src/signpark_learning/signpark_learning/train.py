"""Train the parking policy (SAC + HER) in the 2D environment.

    ros2 run signpark_learning train --name her_v7 --steps 1000000 --level-patience 150000 --save-buffer
    ros2 run signpark_learning train --name sac_check --algo sac --steps 200000 --max-level 0   # quick check
    tensorboard --logdir src/signpark_learning/policies/tb

The curriculum starts next to the goal and moves the start further out once the success rate at the
current level reaches --promote-at, or after --level-patience steps. Level 3 is an aisle start, like
in deployment. Every --eval-every steps the policy is tested at level 3 on fixed seeds; the best one
is kept as <out>/best.zip and the last as <out>/final.zip.

Each checkpoint also writes <out>/state.json, so a stopped run can carry on with `--resume auto`
(same level, same best score, and the replay buffer too if --save-buffer was on).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time

import numpy as np

DEFAULT_OUT = os.path.join('src', 'signpark_learning', 'policies')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default=time.strftime('run_%Y%m%d_%H%M%S'))
    ap.add_argument('--out-root', default=DEFAULT_OUT)
    ap.add_argument('--algo', choices=['her', 'sac'], default='her', help='SAC+HER (default) or plain SAC')
    ap.add_argument('--steps', type=int, default=2_000_000)
    ap.add_argument('--n-envs', type=int, default=4, help='parallel envs (one env step each per round)')
    ap.add_argument('--train-freq', type=int, default=1, help='env rounds between updates')
    ap.add_argument('--gradient-steps', type=int, default=2,
                    help='gradient updates per update; with 4 envs, 2 = 0.5 updates per env step. '
                         'Updates dominate the run time (~20 ms each on this CPU), env steps are ~0.4 ms.')
    ap.add_argument('--level', type=int, default=0, help='starting curriculum level (0-3)')
    ap.add_argument('--max-level', type=int, default=3)
    ap.add_argument('--no-curriculum', action='store_true', help='stay at --level')
    ap.add_argument('--promote-at', type=float, default=0.8, help='success rate to move up a level')
    ap.add_argument('--window', type=int, default=300, help='episodes in the promotion success-rate window')
    ap.add_argument('--level-patience', type=int, default=0,
                    help='promote anyway after this many steps at a level (0 = only on --promote-at); '
                         'guarantees a fixed-budget run reaches level 3 (the deployment start distribution)')
    ap.add_argument('--geometries', default='perpendicular,parallel,angled')
    ap.add_argument('--reward', choices=['rs', 'highway'], default='rs',
                    help="rs: Reeds-Shepp distance (default); highway: highway-env's Euclidean pose distance")
    ap.add_argument('--rs-scale', type=float, default=0.3, help='rs reward: -scale * d_RS^power per step')
    ap.add_argument('--rs-power', type=float, default=0.5, help='her_v6 used --rs-scale 0.1 --rs-power 1')
    ap.add_argument('--no-randomize', action='store_true', help='disable domain randomization')
    ap.add_argument('--eval-every', type=int, default=50_000)
    ap.add_argument('--eval-episodes', type=int, default=10, help='per case (4 cases)')
    ap.add_argument('--checkpoint-every', type=int, default=100_000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4, help='torch CPU threads')
    ap.add_argument('--resume', default='',
                    help="path to a .zip to continue training from, or 'auto' to continue this run "
                         "(--name) from its last checkpoint (<out>/state.json)")
    ap.add_argument('--save-buffer', action='store_true',
                    help='also save the replay buffer at each checkpoint (~0.2-0.5 GB; resume without refill)')
    ap.add_argument('--device', default='auto', help="'auto' (GPU if available), 'cuda' or 'cpu'")
    # SAC / HER hyper-parameters
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--tau', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--buffer', type=int, default=300_000)
    ap.add_argument('--learning-starts', type=int, default=5_000, help='must exceed one episode (400 steps)')
    ap.add_argument('--net', default='256,256,256')
    ap.add_argument('--n-sampled-goal', type=int, default=4)
    return ap.parse_args(argv)


def make_env_fn(args, rank):
    def _f():
        from stable_baselines3.common.monitor import Monitor

        from signpark_learning.env import ParkingEnv
        from signpark_learning.sim import SimConfig
        cfg = SimConfig(randomize=not args.no_randomize)
        geoms = {g: 1.0 for g in args.geometries.split(',')}
        env = ParkingEnv(cfg, level=args.level, geometry_weights=geoms, reward_mode=args.reward,
                         rs_scale=args.rs_scale, rs_power=args.rs_power,
                         seed=args.seed + 1000 * rank)
        return Monitor(env, info_keywords=('is_success',))
    return _f


def main(argv=None):
    args = parse_args(argv)
    import torch
    from stable_baselines3 import SAC, HerReplayBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    from signpark_learning.evaluation import evaluate, format_summary, summarize

    torch.set_num_threads(args.threads)
    out = os.path.join(args.out_root, args.name)
    os.makedirs(out, exist_ok=True)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}', flush=True)
    state_path = os.path.join(out, 'state.json')
    resume_state = None
    if args.resume == 'auto':
        if not os.path.exists(state_path):
            raise SystemExit(f'--resume auto: no {state_path} (no checkpoint yet - start without --resume)')
        with open(state_path) as f:
            resume_state = json.load(f)
        args.resume = resume_state['model']
        args.level = resume_state['level']
        print(f"resuming {args.name} at step {resume_state['step']}, level {args.level}", flush=True)
    with open(os.path.join(out, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    env = DummyVecEnv([make_env_fn(args, i) for i in range(args.n_envs)])
    kw = dict(learning_rate=args.lr, gamma=args.gamma, tau=args.tau, batch_size=args.batch,
              buffer_size=args.buffer, learning_starts=args.learning_starts,
              train_freq=args.train_freq, gradient_steps=args.gradient_steps,
              policy_kwargs=dict(net_arch=[int(n) for n in args.net.split(',')]),
              tensorboard_log=os.path.join(args.out_root, 'tb'), seed=args.seed, verbose=1, device=device)
    if args.algo == 'her':
        kw.update(replay_buffer_class=HerReplayBuffer,
                  replay_buffer_kwargs=dict(n_sampled_goal=args.n_sampled_goal, goal_selection_strategy='future'))
    if args.resume:
        # Don't resume with a different reward: the critic's values all belong to the old one, and
        # when we tried it the policy just froze.
        model = SAC.load(args.resume, env=env, device=device, tensorboard_log=kw['tensorboard_log'])
        buf = (resume_state or {}).get('buffer')
        if buf and os.path.exists(buf):
            model.load_replay_buffer(buf)
            model.learning_starts = model.num_timesteps
            print(f'replay buffer restored ({model.replay_buffer.size()} transitions)', flush=True)
        else:
            # No saved buffer: refill it before training again, or the first updates all reuse a
            # handful of samples.
            model.learning_starts = model.num_timesteps + args.learning_starts
        model.gamma = args.gamma   # the loaded model would otherwise keep its old value
    else:
        model = SAC('MultiInputPolicy', env, **kw)

    from signpark_learning.sim import SimConfig
    # evaluate with the training randomisation, on fixed seeds so checkpoints are comparable
    env_kwargs = dict(cfg=SimConfig(randomize=not args.no_randomize))

    class Curriculum(BaseCallback):
        """Promote the curriculum level, log per-episode stats, evaluate and checkpoint."""

        def __init__(self):
            super().__init__()
            self.level = args.level
            self.level_start = None
            self.recent = collections.deque(maxlen=args.window)
            self.best = -1.0
            if resume_state is not None and os.path.exists(os.path.join(out, 'best.json')):
                with open(os.path.join(out, 'best.json')) as f:
                    a = json.load(f)['summary']['all']
                self.best = a['success'] - 0.5 * a['collision']
            self.next_eval = args.eval_every
            self.next_ckpt = args.checkpoint_every
            self.t0 = time.time()

        def _on_training_start(self):
            # after a resume num_timesteps continues from the checkpoint
            self.next_eval = self.num_timesteps + args.eval_every
            self.next_ckpt = self.num_timesteps + args.checkpoint_every
            self.level_start = (resume_state or {}).get('level_start', self.num_timesteps)

        def _on_step(self):
            for info in self.locals['infos']:
                st = info.get('episode_stats')
                if st is None:
                    continue
                if st['level'] == self.level:
                    self.recent.append(st['success'])
                self.logger.record_mean('park/success', float(st['success']))
                self.logger.record_mean('park/collisions', float(st['collisions']))
                self.logger.record_mean('park/gear_changes', float(st['gear_changes']))
                # a policy that freezes in place shows up here first
                self.logger.record_mean('park/path_length', float(st['path_length']))
                self.logger.record_mean(f'park_{st["geometry"]}/success', float(st['success']))
                self.logger.record_mean(f'park_level{st["level"]}/success', float(st['success']))
            self.logger.record('curriculum/level', self.level)
            ready = len(self.recent) == self.recent.maxlen and np.mean(self.recent) >= args.promote_at
            patience = args.level_patience and self.num_timesteps - self.level_start >= args.level_patience
            if not args.no_curriculum and self.level < args.max_level and (ready or patience):
                if not ready:
                    print(f'[curriculum] step {self.num_timesteps}: level {self.level} patience reached '
                          f'(success {np.mean(self.recent) if self.recent else 0:.2f})', flush=True)
                self.level += 1
                self.level_start = self.num_timesteps
                self.recent.clear()
                self.training_env.env_method('set_level', self.level)
                print(f'[curriculum] step {self.num_timesteps}: level -> {self.level}', flush=True)
                self.model.save(os.path.join(out, f'level{self.level - 1}_done.zip'))
            if self.num_timesteps >= self.next_ckpt:
                self.next_ckpt += args.checkpoint_every
                self.checkpoint()
            if self.num_timesteps >= self.next_eval:
                self.next_eval += args.eval_every
                self.run_eval()
            return True

        def checkpoint(self):
            path = os.path.join(out, f'ckpt_{self.num_timesteps}.zip')
            self.model.save(path)
            st = dict(step=self.num_timesteps, level=self.level, level_start=self.level_start, model=path, buffer=None)
            if args.save_buffer:
                st['buffer'] = os.path.join(out, 'replay_buffer.pkl')
                tmp = st['buffer'] + '.tmp.pkl'
                self.model.save_replay_buffer(tmp)
                os.replace(tmp, st['buffer'])       # atomic, so a crash can't leave half a buffer
            with open(state_path + '.tmp', 'w') as f:
                json.dump(st, f, indent=2)
            os.replace(state_path + '.tmp', state_path)

        def run_eval(self):
            t = time.time()
            lvl = min(args.max_level, 3)
            s = summarize(evaluate(self.model, n_per_case=args.eval_episodes, level=lvl, env_kwargs=env_kwargs))
            for case, v in s.items():
                self.logger.record(f'eval/{case}_success', v['success'])
            self.logger.record('eval/collision', s['all']['collision'])
            sps = self.num_timesteps / max(time.time() - self.t0, 1e-6)
            print(format_summary(s, f'[eval] step {self.num_timesteps} level-{lvl} starts '
                                    f'(train level {self.level}, {sps:.0f} steps/s, eval {time.time() - t:.0f}s)'),
                  flush=True)
            score = s['all']['success'] - 0.5 * s['all']['collision']
            if score > self.best:
                self.best = score
                self.model.save(os.path.join(out, 'best.zip'))
                with open(os.path.join(out, 'best.json'), 'w') as f:
                    json.dump(dict(step=self.num_timesteps, train_level=self.level, summary=s), f, indent=2)

    cb = Curriculum()
    try:
        # with --resume auto, --steps is the total for the run, so the same command can be re-run
        steps = max(0, args.steps - model.num_timesteps) if resume_state else args.steps
        model.learn(total_timesteps=steps, callback=cb, tb_log_name=args.name,
                    reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print('interrupted - saving')
    model.save(os.path.join(out, 'final.zip'))
    cb.run_eval()
    print(f'saved {out}/final.zip (best: {out}/best.zip)')


if __name__ == '__main__':
    main()
