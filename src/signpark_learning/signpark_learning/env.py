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
  0-2  backed out of the goal along the way in, growing distance / offset / heading error
       (perpendicular + angled: out towards the aisle; parallel: out sideways into the aisle)
  3    in the aisle near the spot, where the planner hands over in deployment
At level k, 30% of the episodes are drawn from the lower levels so nothing is forgotten.

Why "backed out" and not "anywhere around the goal": a car cannot move sideways, so a start
*inside* the spot with a lateral offset needs a pull-out-and-re-enter maneuver. In the first
run (her_v1) ~1/3 of such level-0 starts ended as near misses (0.22-0.30 m lateral) with the
car shuffling back and forth, and success plateaued at ~65%. From outside the spot the lateral
error is corrected on the way in, like a driver (and like the planner hand-over) does.

Reward (reward_mode='rs', default), per step:
    -rs_scale * d_RS^rs_power  - collision_penalty * collision - gear_change_penalty * gear change
    + success_reward on the success step (which ends the episode)
d_RS is the Reeds-Shepp distance (reeds_shepp.py: shortest forward/reverse path at the car's minimum
turning radius, no obstacles) from the car to the edge of the success tolerance around the goal.

Why not highway-env's reward (reward_mode='highway': -weighted p-norm pose distance + success bonus,
used for her_v1-v3): a car cannot move sideways, and for back-in, parallel and near-miss corrections
the right path first moves *away* from the goal in Euclidean terms. Under that reward sitting next to
the goal was the optimal policy (a near miss 0.3 m off costs ~-9 forever, the 60-step pull-out and
re-enter ~-17): perpendicular plateaued at ~67% at level 2, and from aisle starts only angled spots
(where the car drives straight in) were learned. her_v5 added a time cost and a 5x success/collision
weight to the same Euclidean distance on a pre-trained model: the policy froze. Along the optimal
Reeds-Shepp path d_RS shrinks by exactly the distance driven, so the reward has no such trap
(obstacles aside), and stopping anywhere but the goal always costs rs_scale * d_RS^rs_power per step.
rs_power = 0.5 (like highway-env's p = 0.5) keeps the last decimetres worth driving: her_v6 used
-0.1 * d_RS and stalled at level 1 with near misses (0.3-0.6 m along the spot, rocking back and forth)
because 0.3 m short of the goal cost only ~0.03 per step. Any increasing function of d_RS keeps the
no-trap property (it still decreases along the optimal path).
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from signpark_learning.reeds_shepp import rs_length_unit, rs_length_unit_scalar
from signpark_learning.sim import (CarState, ParkingSim, SimConfig, build_observation, from_spot_frame)
from signpark_navigation.maneuver import wrap

# Start = goal backed out along the way in (spot frame), per level:
#   perpendicular / angled: (distance out towards the aisle (min, max) m, lateral +- m, heading +- deg)
#   parallel:               (sideways out into the aisle (min, max) m, along the curb +- m, heading +- deg)
APPROACH_LEVELS = {
    'perpendicular': [((1.0, 2.0), 0.1, 5.0), ((1.5, 3.5), 0.35, 15.0), ((3.0, 5.0), 0.8, 45.0)],
    'angled': [((1.0, 2.0), 0.1, 5.0), ((1.5, 3.5), 0.35, 15.0), ((3.0, 5.0), 0.8, 45.0)],
}
# Parallel: start part-way along a simulated *exit* path (optional straight reverse b, forward with the
# wheels turned towards the aisle for an arc a, counter-steer for a, straight e). Reversed in time this
# is the classic parallel-park maneuver, so every start is solvable. Per level: range of path length (m)
# from the goal to the start. (her_v2 first tried sideways offsets of 0.3-0.8 m next to the goal: the car
# sat alongside the spot and never learned the S-maneuver that a small sideways shift needs.)
PARALLEL_EXIT_LEVELS = [(0.5, 2.0), (2.0, 4.5), (4.5, 9.0)]
PARALLEL_NOISE = (0.05, 2.0)   # m lateral, deg heading added to the start pose
AISLE_LEVEL = 3
MAX_LEVEL = 3

# Aisle start window relative to the spot entry (map frame; the lot's traffic drives +x).
AISLE_WINDOW = {
    # x range relative to the entry point, y range (absolute), yaw +- deg around +x
    'perpendicular': ((-9.0, 3.0), (-1.5, 1.5), 15.0),
    'angled': ((-9.0, 3.0), (-1.5, 1.5), 15.0),
    'parallel': ((-6.0, 7.0), (-2.0, 1.0), 10.0),
}


# per reward mode: default (collision_penalty, success_reward, gear_change_penalty)
REWARD_DEFAULTS = {'rs': (1.0, 2.0, 0.1), 'highway': (2.0, 1.0, 0.15)}
# d_RS is measured to the edge of this box around the goal (goal frame): longitudinal, lateral (m),
# heading (deg). Inside SimConfig's success tolerance (0.2 m radial, 4 deg) with some margin.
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
        if level < AISLE_LEVEL and spot.geometry == 'parallel':
            pose = self._parallel_exit_start(ep, *PARALLEL_EXIT_LEVELS[level])
            if pose is None:
                return None
            x, y, yaw = pose
        elif level < AISLE_LEVEL:
            (d0, d1), r2, ry = APPROACH_LEVELS[spot.geometry][level]
            gx, gy, gyaw = self.sim.goal_spot()
            # spot frame -x points out of the spot to the aisle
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
            return None   # already parked: a free success teaches nothing
        return CarState(x, y, yaw, 0.0, 0.0)

    def _parallel_exit_start(self, ep, s_min, s_max, ds=0.05):
        """Pose at path length s in [s_min, s_max] along a random collision-free exit path from the goal."""
        rng, car = self.sim.rng, self.car
        k = rng.uniform(0.75, 1.0) * car.max_steer          # steering used (aisle side = left = +)
        b = rng.uniform(0.0, 1.0)                            # straight reverse first (uses the rear slack)
        a = rng.uniform(1.8, 3.2)                            # arc length of each of the two turns
        e = rng.uniform(0.0, 3.0)                            # straight forward at the end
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
                    return None                              # this exit path is blocked: resample
                if s >= s_target:
                    ln, hn = PARALLEL_NOISE
                    c, sn = math.cos(yaw), math.sin(yaw)
                    off = rng.uniform(-ln, ln)
                    return x - sn * off, y + c * off, wrap(yaw + math.radians(rng.uniform(-hn, hn)))
        return None                                          # path shorter than s_target: resample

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
        if np.ndim(ex) == 0:      # env.step: one pose (the array version is ~50x slower on one)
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
