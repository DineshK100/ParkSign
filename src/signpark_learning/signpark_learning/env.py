"""Goal-conditioned parking environment for SAC + HER.

Same layout as highway-env's ParkingEnv (dict observation with achieved/desired goal and a
HER-friendly compute_reward), but on our lot and car (see sim.py). Everything is in the target
spot's frame:
  observation    [v / v_max, steer / max_steer, 36 lidar sectors / ray_max]
  achieved_goal  [x / 10, y / 10, cos yaw, sin yaw] of the car
  desired_goal   the same for the goal pose (flipped for back-in)
  action         [acceleration, steering], both in [-1, 1]

Curriculum: levels 0-2 start the car backed out of the spot along the way in, a bit further each
level; level 3 starts it anywhere in the aisle. 30% of episodes replay a lower level.

Reward ('rs'): -rs_scale * d_RS^rs_power per step, where d_RS is the Reeds-Shepp distance (shortest
forward/reverse path at the car's turning radius) to the goal's tolerance box, minus collision and
gear-change penalties, plus a bonus on success. We moved away from highway-env's Euclidean reward
('highway') because a car can't move sideways: next to the goal, the right move often increases
the straight-line distance first, so stopping short ended up being the best policy. The Reeds-Shepp
distance drops by exactly the distance driven along the best path, so that trap is gone. The square
root keeps the last few centimetres worth driving. docs/report_rl.md has the full story.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from signpark_learning.reeds_shepp import rs_length_unit, rs_length_unit_scalar
from signpark_learning.sim import (CarState, ParkingSim, SimConfig, build_observation, from_spot_frame)
from signpark_navigation.maneuver import wrap

# Start poses for levels 0-2, backed out of the spot: (distance out (min, max) m, lateral +- m,
# heading +- deg)
APPROACH_LEVELS = {
    'perpendicular': [((1.0, 2.0), 0.1, 5.0), ((1.5, 3.5), 0.35, 15.0), ((3.0, 5.0), 0.8, 45.0)],
    'angled': [((1.0, 2.0), 0.1, 5.0), ((1.5, 3.5), 0.35, 15.0), ((3.0, 5.0), 0.8, 45.0)],
}
# Parallel spots start somewhere along a simulated exit path instead. Driven backwards, that path is
# a normal parallel-parking maneuver, so every start can be solved. Per level: how far along it (m).
PARALLEL_EXIT_LEVELS = [(0.5, 2.0), (2.0, 4.5), (4.5, 9.0)]
PARALLEL_NOISE = (0.05, 2.0)   # lateral (m), heading (deg)
AISLE_LEVEL = 3
MAX_LEVEL = 3

# Level 3: x range relative to the spot entry, y range, heading +- deg (traffic drives along +x)
AISLE_WINDOW = {
    'perpendicular': ((-9.0, 3.0), (-1.5, 1.5), 15.0),
    'angled': ((-9.0, 3.0), (-1.5, 1.5), 15.0),
    'parallel': ((-6.0, 7.0), (-2.0, 1.0), 10.0),
}


# (collision_penalty, success_reward, gear_change_penalty) per reward mode
REWARD_DEFAULTS = {'rs': (1.0, 2.0, 0.1), 'highway': (2.0, 1.0, 0.15)}
# Tolerance box for d_RS: along (m), across (m), heading (deg). A bit tighter than the success check.
RS_TOL = (0.12, 0.12, 3.0)


class ParkingEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, cfg: SimConfig | None = None, level: int = 0,
                 geometry_weights: dict | None = None, reward_mode: str = 'rs', rs_scale: float = 0.3,
                 rs_power: float = 0.5,
                 reward_weights=(1.0, 1.0, 0.3, 0.3), reward_p: float = 0.5,
                 collision_penalty: float | None = None, success_reward: float | None = None,
                 gear_change_penalty: float | None = None, terminate_on_collision: bool = False,
                 lower_level_frac: float = 0.3, seed: int | None = None):
        super().__init__()
        self.cfg = cfg or SimConfig()
        self.sim = ParkingSim(self.cfg)
        self.car = self.sim.car
        self.level = level
        self.geometry_weights = geometry_weights or {'perpendicular': 1.0, 'parallel': 1.0, 'angled': 1.0}
        self.w = np.asarray(reward_weights, dtype=np.float64)
        self.p = reward_p
        if reward_mode not in REWARD_DEFAULTS:
            raise ValueError(f'reward_mode must be one of {list(REWARD_DEFAULTS)}')
        self.reward_mode = reward_mode
        self.rs_scale = rs_scale
        self.rs_power = rs_power
        self.turn_radius = self.car.min_turning_radius
        dc, ds, dg = REWARD_DEFAULTS[reward_mode]
        self.collision_penalty = dc if collision_penalty is None else collision_penalty
        self.success_reward = ds if success_reward is None else success_reward
        self.gear_change_penalty = dg if gear_change_penalty is None else gear_change_penalty
        self.terminate_on_collision = terminate_on_collision
        self.lower_level_frac = lower_level_frac
        n_obs = 2 + self.cfg.n_rays
        obs_low = np.array([-1.0, -1.0] + [0.0] * self.cfg.n_rays, dtype=np.float32)
        goal_high = np.array([10.0, 10.0, 1.0, 1.0], dtype=np.float32)   # +-100 m covers the lot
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
        if level < AISLE_LEVEL and spot.geometry == 'parallel':
            pose = self._parallel_exit_start(ep, *PARALLEL_EXIT_LEVELS[level])
            if pose is None:
                return None
            x, y, yaw = pose
        elif level < AISLE_LEVEL:
            (d0, d1), r2, ry = APPROACH_LEVELS[spot.geometry][level]
            gx, gy, gyaw = self.sim.goal_spot()
            # -x in the spot frame points out towards the aisle
            xs, ys = gx - rng.uniform(d0, d1), gy + rng.uniform(-r2, r2)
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
            return None   # already parked, nothing to learn
        return CarState(x, y, yaw, 0.0, 0.0)

    def _parallel_exit_start(self, ep, s_min, s_max, ds=0.05):
        """Random point along a random exit path out of a parallel spot, or None if it hits something."""
        rng, car = self.sim.rng, self.car
        k = rng.uniform(0.75, 1.0) * car.max_steer          # left = towards the aisle
        b = rng.uniform(0.0, 1.0)                            # back up a little first
        a = rng.uniform(1.8, 3.2)                            # length of each of the two arcs
        e = rng.uniform(0.0, 3.0)                            # straight bit at the end
        plan = [(-1, 0.0, b), (1, k, a), (1, -k, a), (1, 0.0, e)]
        s_target = rng.uniform(s_min, s_max)
        x, y, yaw = ep.goal
        s = 0.0
        for direction, steer, length in plan:
            kappa = math.tan(steer) / car.wheelbase
            n = int(round(length / ds))
            for _ in range(n):
                d = direction * ds
                if abs(kappa) < 1e-9:
                    x, y = x + d * math.cos(yaw), y + d * math.sin(yaw)
                else:
                    nyaw = yaw + d * kappa
                    x += (math.sin(nyaw) - math.sin(yaw)) / kappa
                    y += (math.cos(yaw) - math.cos(nyaw)) / kappa
                    yaw = nyaw
                s += ds
                if self.sim.collides(x, y, yaw):
                    return None
                if s >= s_target:
                    ln, hn = PARALLEL_NOISE
                    c, sn = math.cos(yaw), math.sin(yaw)
                    off = rng.uniform(-ln, ln)
                    return x - sn * off, y + c * off, wrap(yaw + math.radians(rng.uniform(-hn, hn)))
        return None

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
        # Keep this small, HER stores every info dict in the replay buffer.
        info = {'collision': collided, 'gear_change': gear, 'speed': abs(st.v), 'is_success': success}
        # Same computation HER uses for relabelled goals.
        reward = float(self.compute_reward(obs['achieved_goal'], obs['desired_goal'], info))
        terminated = success or (collided and self.terminate_on_collision)
        truncated = self.steps >= self.cfg.max_steps
        if terminated or truncated:
            info['episode_stats'] = dict(self.ep_stats, success=success, pos_err=pos_err, yaw_err=yaw_err,
                                         steps=self.steps, time_s=self.steps * self.cfg.dt)
        return obs, reward, terminated, truncated, info

    # -- reward (vectorised, HER calls it on whole batches) ------------------------------

    def _tolerance_mask(self, achieved, desired):
        s = self.cfg.pos_scale
        pos = np.linalg.norm((achieved[..., :2] - desired[..., :2]) * s, axis=-1)
        cos_d = np.clip(np.sum(achieved[..., 2:] * desired[..., 2:], axis=-1), -1.0, 1.0)
        yaw = np.degrees(np.arccos(cos_d))
        return (pos <= self.cfg.pos_tol) & (yaw <= self.cfg.yaw_tol_deg)

    def rs_to_goal(self, achieved, desired):
        """Reeds-Shepp distance (m) from the achieved pose to the tolerance box around the desired one."""
        sc = self.cfg.pos_scale
        ax, ay = achieved[..., 0] * sc, achieved[..., 1] * sc
        dx, dy = desired[..., 0] * sc, desired[..., 1] * sc
        ayaw = np.arctan2(achieved[..., 3], achieved[..., 2])
        dyaw = np.arctan2(desired[..., 3], desired[..., 2])
        c, s = np.cos(dyaw), np.sin(dyaw)
        ex, ey = c * (ax - dx) + s * (ay - dy), -s * (ax - dx) + c * (ay - dy)   # car in the goal frame
        epsi = np.arctan2(np.sin(ayaw - dyaw), np.cos(ayaw - dyaw))
        tx, ty, tpsi = RS_TOL
        tpsi = math.radians(tpsi)
        ex, ey, epsi = ex - np.clip(ex, -tx, tx), ey - np.clip(ey, -ty, ty), epsi - np.clip(epsi, -tpsi, tpsi)
        r = self.turn_radius
        if np.ndim(ex) == 0:      # single pose: the scalar version is ~50x faster
            return r * rs_length_unit_scalar(ex / r, ey / r, epsi)
        return r * rs_length_unit(ex / r, ey / r, epsi)

    def compute_reward(self, achieved_goal, desired_goal, info):
        achieved = np.asarray(achieved_goal, dtype=np.float64)
        desired = np.asarray(desired_goal, dtype=np.float64)
        if isinstance(info, dict):
            infos = [info]
        else:
            infos = list(info)
        coll = np.array([i.get('collision', False) for i in infos], dtype=np.float64)
        gear = np.array([i.get('gear_change', False) for i in infos], dtype=np.float64)
        slow = np.array([i.get('speed', 0.0) <= self.cfg.stop_speed for i in infos], dtype=np.float64)
        success = self._tolerance_mask(achieved, desired) * slow
        if self.reward_mode == 'rs':
            dist = self.rs_scale * np.power(self.rs_to_goal(achieved, desired), self.rs_power)
        else:
            dist = np.power(np.abs(achieved - desired) @ self.w, self.p)
        r = (-dist * (1.0 - success) + self.success_reward * success
             - self.collision_penalty * coll - self.gear_change_penalty * gear)
        if isinstance(info, dict):
            return r.reshape(-1)[0] if np.ndim(r) else r
        return r
