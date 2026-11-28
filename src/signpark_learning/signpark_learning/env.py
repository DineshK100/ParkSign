"""Goal-conditioned Gymnasium parking environment (SAC + HER).

Design follows highway-env's ParkingEnv (dict observation with achieved/desired goal, reward =
-(weighted p-norm distance to the goal), HER-compatible compute_reward), but runs on the SignPark
lot geometry and car (see sim.py).

Observation (all in the target spot's frame):
  observation   [v / v_max, steer / max_steer, 36 lidar sectors / ray_max]
  achieved_goal [x / 10, y / 10, cos yaw, sin yaw]   car base_link pose
  desired_goal  [x / 10, y / 10, cos yaw, sin yaw]   goal pose from the sign (back-in = flipped)
Action: [acceleration, steering angle] in [-1, 1].

Curriculum levels (start pose distribution):
  0-2  near the goal, growing perturbation (learn the final maneuver first)
  3    in the aisle near the spot, where the planner hands over in deployment
At level k, 30% of the episodes are drawn from the lower levels so nothing is forgotten.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from signpark_learning.sim import (CarState, ParkingSim, SimConfig, build_observation, from_spot_frame)
from signpark_navigation.maneuver import wrap

# (along the spot axis m, across m, heading deg) perturbation of the goal pose per level
NEAR_GOAL_LEVELS = [(0.8, 0.3, 10.0), (2.0, 0.6, 25.0), (4.0, 1.0, 45.0)]
AISLE_LEVEL = 3
MAX_LEVEL = 3

# Aisle start window relative to the spot entry (map frame; the lot's traffic drives +x).
AISLE_WINDOW = {
    # x range relative to the entry point, y range (absolute), yaw +- deg around +x
    'perpendicular': ((-9.0, 3.0), (-1.5, 1.5), 15.0),
    'angled': ((-9.0, 3.0), (-1.5, 1.5), 15.0),
    'parallel': ((-6.0, 7.0), (-2.0, 1.0), 10.0),
}


class ParkingEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, cfg: SimConfig | None = None, level: int = 0,
                 geometry_weights: dict | None = None, reward_weights=(1.0, 1.0, 0.3, 0.3),
                 reward_p: float = 0.5, collision_penalty: float = 2.0, success_reward: float = 1.0,
                 gear_change_penalty: float = 0.05, terminate_on_collision: bool = False,
                 lower_level_frac: float = 0.3, seed: int | None = None):
        super().__init__()
        self.cfg = cfg or SimConfig()
        self.sim = ParkingSim(self.cfg)
        self.car = self.sim.car
        self.level = level
        self.geometry_weights = geometry_weights or {'perpendicular': 1.0, 'parallel': 1.0, 'angled': 1.0}
        self.w = np.asarray(reward_weights, dtype=np.float64)
        self.p = reward_p
        self.collision_penalty = collision_penalty
        self.success_reward = success_reward
        self.gear_change_penalty = gear_change_penalty
        self.terminate_on_collision = terminate_on_collision
        self.lower_level_frac = lower_level_frac
        n_obs = 2 + self.cfg.n_rays
        obs_low = np.array([-1.0, -1.0] + [0.0] * self.cfg.n_rays, dtype=np.float32)
        goal_high = np.array([10.0, 10.0, 1.0, 1.0], dtype=np.float32)   # +-100 m: whole lot
        self.observation_space = spaces.Dict({
            'observation': spaces.Box(obs_low, np.ones(n_obs, np.float32), dtype=np.float32),
            'achieved_goal': spaces.Box(-goal_high, goal_high, dtype=np.float32),
            'desired_goal': spaces.Box(-goal_high, goal_high, dtype=np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.steps = 0
        self.ep_stats = {}
        if seed is not None:
            self.sim.seed(seed)

    # -- curriculum ---------------------------------------------------------------

    def set_level(self, level: int):
        self.level = int(np.clip(level, 0, MAX_LEVEL))

    def set_geometry_weights(self, weights: dict):
        self.geometry_weights = dict(weights)

    def _sample_start(self, ep, level) -> CarState | None:
        rng, spot = self.sim.rng, ep.spot
        if level < AISLE_LEVEL:
            ra, rc, ry = NEAR_GOAL_LEVELS[level]
            gx, gy, gyaw = self.sim.goal_spot()
            xs = gx + rng.uniform(-ra, ra)
            ys = gy + rng.uniform(-rc, rc)
            yaws = gyaw + math.radians(rng.uniform(-ry, ry))
            x, y, yaw = from_spot_frame(spot, xs, ys, yaws)
        else:
            (x0, x1), (y0, y1), ry = AISLE_WINDOW[spot.geometry]
            if spot.geometry == 'parallel':
                ex = spot.cx
            else:
                ex = spot.cx - spot.length / 2 * math.cos(spot.yaw)
            b = ep.lot.bounds
            x = float(np.clip(ex + rng.uniform(x0, x1), b['xmin'] + 4.0, b['xmax'] - 5.0))
            y = rng.uniform(y0, y1)
            yaw = wrap(math.radians(rng.uniform(-ry, ry)))
        if self.sim.collides(x, y, yaw):
            return None
        g = ep.goal
        if math.hypot(x - g[0], y - g[1]) <= 1.5 * self.cfg.pos_tol and \
                abs(math.degrees(wrap(yaw - g[2]))) <= 1.5 * self.cfg.yaw_tol_deg:
            return None   # already parked: a free success teaches nothing
        return CarState(x, y, yaw, 0.0, 0.0)

    # -- gym API ----------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim.seed(seed)
        options = options or {}
        level = options.get('level', self.level)
        if level > 0 and 'level' not in options and self.sim.rng.random() < self.lower_level_frac:
            level = self.sim.rng.randint(0, level - 1)
        for _ in range(100):
            ep = self.sim.make_episode(geometry=options.get('geometry'), spot_id=options.get('spot_id'),
                                       sign_class=options.get('sign_class'),
                                       geometry_weights=self.geometry_weights)
            self.sim.ep = ep
            start = options.get('start')
            start = CarState(*start, 0.0, 0.0) if start is not None else self._sample_start(ep, level)
            if start is not None:
                break
        else:
            raise RuntimeError('could not sample a collision-free start pose')
        self.sim.reset(ep, start)
        self.steps = 0
        self.last_dir = 0
        self.ep_stats = dict(level=level, geometry=ep.spot.geometry, sign_class=ep.sign_class,
                             spot_id=ep.spot.id, collisions=0, gear_changes=0, path_length=0.0)
        return self._obs(), {}

    def _obs(self):
        st = self.sim.state
        return build_observation(self.cfg, self.car, self.sim.pose_spot(), self.sim.goal_spot(),
                                 st.v, st.steer, self.sim.lidar())

    def step(self, action):
        x0, y0 = self.sim.state.x, self.sim.state.y
        collided = self.sim.step(action)
        st = self.sim.state
        self.steps += 1
        self.ep_stats['path_length'] += math.hypot(st.x - x0, st.y - y0)
        d = 1 if st.v > 0.05 else (-1 if st.v < -0.05 else 0)
        gear = bool(d and self.last_dir and d != self.last_dir)
        if d:
            self.last_dir = d
        self.ep_stats['collisions'] += int(collided)
        self.ep_stats['gear_changes'] += int(gear)

        obs = self._obs()
        pos_err, yaw_err = self.sim.errors()
        success = pos_err <= self.cfg.pos_tol and yaw_err <= self.cfg.yaw_tol_deg and abs(st.v) <= self.cfg.stop_speed
        # Kept small on purpose: HER stores every info dict in the replay buffer.
        info = {'collision': collided, 'gear_change': gear, 'speed': abs(st.v), 'is_success': success}
        # Reward from the observed goal vectors, exactly as HER recomputes it for relabelled goals.
        reward = float(self.compute_reward(obs['achieved_goal'], obs['desired_goal'], info))
        terminated = success or (collided and self.terminate_on_collision)
        truncated = self.steps >= self.cfg.max_steps
        if terminated or truncated:
            info['episode_stats'] = dict(self.ep_stats, success=success, pos_err=pos_err, yaw_err=yaw_err,
                                         steps=self.steps, time_s=self.steps * self.cfg.dt)
        return obs, reward, terminated, truncated, info

    # -- reward (vectorized for HER) ------------------------------------------------------

    def _tolerance_mask(self, achieved, desired):
        s = self.cfg.pos_scale
        pos = np.linalg.norm((achieved[..., :2] - desired[..., :2]) * s, axis=-1)
        cos_d = np.clip(np.sum(achieved[..., 2:] * desired[..., 2:], axis=-1), -1.0, 1.0)
        yaw = np.degrees(np.arccos(cos_d))
        return (pos <= self.cfg.pos_tol) & (yaw <= self.cfg.yaw_tol_deg)

    def compute_reward(self, achieved_goal, desired_goal, info):
        achieved = np.asarray(achieved_goal, dtype=np.float64)
        desired = np.asarray(desired_goal, dtype=np.float64)
        dist = np.power(np.abs(achieved - desired) @ self.w, self.p)
        if isinstance(info, dict):
            infos = [info]
        else:
            infos = list(info)
        coll = np.array([i.get('collision', False) for i in infos], dtype=np.float64)
        gear = np.array([i.get('gear_change', False) for i in infos], dtype=np.float64)
        slow = np.array([i.get('speed', 0.0) <= self.cfg.stop_speed for i in infos], dtype=np.float64)
        success = self._tolerance_mask(achieved, desired) * slow
        r = -dist - self.collision_penalty * coll - self.gear_change_penalty * gear + self.success_reward * success
        if isinstance(info, dict):
            return r.reshape(-1)[0] if np.ndim(r) else r
        return r
