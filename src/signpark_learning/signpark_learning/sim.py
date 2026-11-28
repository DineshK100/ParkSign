"""2D parking simulator for RL (plain numpy, no ROS, no Gymnasium).

Built from the same sources as the Gazebo world so the geometry never drifts apart:
  car:        signpark_description.car.load_car()     (wheelbase, steering limit, footprint)
  obstacles:  signpark_gazebo.world_gen.obstacles()   (walls, curb, sign posts, parked cars)
  collisions: signpark_gazebo.collision               (exact footprint vs. rectangles)
  goal pose:  signpark_navigation.maneuver.park_goal() (sign class -> base_link goal pose)

Everything the policy sees is expressed in the *spot frame*: origin at the target spot's
center, x axis = the spot's "into the spot" heading. One policy then works for every spot.

The pieces the ROS node needs at deploy time (observation layout, lidar sector reduction,
action -> command conversion) live here too, so training and deployment use the same code.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

import numpy as np

from signpark_description.car import CarParams, load_car
from signpark_gazebo.collision import ObstacleSet, car_polygon, rect_corners
from signpark_gazebo.lot import Lot, Spot, load_layout
from signpark_gazebo.world_gen import obstacles
from signpark_navigation.maneuver import park_goal, wrap

# Obstacle kinds the lidar can see. The lidar is 1.35 m above the ground: it sees walls (2 m),
# parked cars (0.2-1.5 m) and sign poles, but NOT the 0.15 m curb behind the parallel spots.
LIDAR_VISIBLE = ('wall', 'car', 'post')
# Gazebo's lidar hits the pole *visual* (radius 0.04 m, world_gen._sign_post); obstacles() models the
# post as a 0.12 m box (the collision cylinder). The lidar map uses the visual size.
LIDAR_POST_SIZE = 0.08

GEOMETRY_CLASSES = {'perpendicular': ('head_in', 'back_in'), 'parallel': ('parallel',), 'angled': ('angled',)}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    dt: float = 0.1                  # s per policy step (policy runs at 10 Hz)
    substeps: int = 4                # integration substeps per policy step
    v_max: float = 1.2               # m/s forward (same as the planner's tracker)
    v_max_reverse: float = 0.8       # m/s reverse
    accel_max: float = 1.0           # m/s^2 commanded by the policy (Gazebo plugin allows 1.5)
    steer_rate: float = 1.5          # rad/s steering slew rate
    n_rays: int = 36                 # lidar sectors in the observation
    # The 2D sim casts Gazebo's exact beam pattern (car.yaml lidar.samples over -3.14159..3.14159) and
    # reduces it with scan_to_sectors(), like the ROS node does with the real /scan. With fewer rays
    # the thin (0.12 m) sign poles were missed between rays while Gazebo's 1-degree beams caught them.
    lidar_angle_min: float = -3.14159
    lidar_angle_max: float = 3.14159
    ray_max: float = 10.0            # m, lidar readings are clipped here (and normalized by it)
    pos_scale: float = 10.0          # m, pose normalization in the goal vectors
    # success = within tolerance and (almost) stopped. Slightly tighter than park_server's
    # 0.25 m / 5 deg so a policy that succeeds here has margin in Gazebo.
    pos_tol: float = 0.20
    yaw_tol_deg: float = 4.0
    stop_speed: float = 0.15
    max_steps: int = 400             # 40 s (park_server's rl_timeout is 60 s)
    occupancy: tuple = (0.2, 0.7)    # neighbor occupancy probability, sampled per episode
    # domain randomization (applied when randomize=True)
    randomize: bool = True
    steer_gain: tuple = (0.92, 1.05)       # achieved / commanded curvature
    steer_rate_range: tuple = (1.0, 2.0)   # rad/s
    accel_scale: tuple = (0.8, 1.2)
    max_delay_steps: int = 1               # action delay 0..N policy steps
    lidar_noise: float = 0.03              # m (std)
    lidar_dropout: float = 0.01            # fraction of sectors reading ray_max
    pose_noise: tuple = (0.01, math.radians(0.3))  # m, rad (std); Gazebo odom is ground truth
    car_jitter: tuple = (0.3, 0.25, math.radians(4.0))  # parked cars: along, across (m), yaw (rad)


@dataclass
class CarState:
    x: float = 0.0       # base_link (rear axle center), map frame
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0       # m/s, signed (negative = reversing)
    steer: float = 0.0   # rad, bicycle-model steering angle


@dataclass
class Episode:
    """Everything that is fixed for one episode."""
    lot: Lot
    spot: Spot
    sign_class: str
    goal: np.ndarray                 # (x, y, yaw) of base_link, map frame
    obs_set: ObstacleSet             # for collisions (includes the curb)
    segments: np.ndarray             # (M, 4) lidar-visible obstacle edges x0, y0, x1, y1
    steer_gain: float = 1.0
    steer_rate: float = 1.5
    accel_scale: float = 1.0
    delay: int = 0
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

def to_spot_frame(spot, x, y, yaw):
    """Map-frame pose -> spot frame (origin = spot center, x = into-spot heading)."""
    c, s = math.cos(spot.yaw), math.sin(spot.yaw)
    dx, dy = x - spot.cx, y - spot.cy
    return c * dx + s * dy, -s * dx + c * dy, wrap(yaw - spot.yaw)


def from_spot_frame(spot, xs, ys, yaws):
    c, s = math.cos(spot.yaw), math.sin(spot.yaw)
    return spot.cx + c * xs - s * ys, spot.cy + s * xs + c * ys, wrap(yaws + spot.yaw)


def goal_vector(xs, ys, yaws, pos_scale):
    """Pose (spot frame) -> the 4-vector used as achieved/desired goal."""
    return np.array([xs / pos_scale, ys / pos_scale, math.cos(yaws), math.sin(yaws)], dtype=np.float32)


# ---------------------------------------------------------------------------
# Lidar
# ---------------------------------------------------------------------------

def sector_angles(n_rays):
    """Center angle of each lidar sector (base_link frame), starting at -pi like Gazebo's scan."""
    return -math.pi + (np.arange(n_rays) + 0.5) * (2 * math.pi / n_rays)


def obstacle_segments(rects, kinds=LIDAR_VISIBLE, post_size=LIDAR_POST_SIZE):
    segs = []
    for (cx, cy, yaw, sx, sy, kind) in rects:
        if kind not in kinds:
            continue
        if kind == 'post':
            sx = sy = post_size
        p = rect_corners(cx, cy, yaw, sx, sy)
        for i in range(4):
            segs.append((*p[i], *p[(i + 1) % 4]))
    return np.array(segs, dtype=np.float64).reshape(-1, 4)


def cast_rays(ox, oy, angles, segments, max_range):
    """Distance from (ox, oy) along each map-frame angle to the nearest segment (vectorized)."""
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]           # (R,1)
    x0, y0, x1, y1 = (segments[:, i][None, :] for i in range(4))        # (1,M)
    ex, ey = x1 - x0, y1 - y0
    denom = dx * ey - dy * ex                                           # (R,M)
    wx, wy = x0 - ox, y0 - oy
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (wx * ey - wy * ex) / denom        # distance along the ray
        u = (wx * dy - wy * dx) / denom        # position along the segment (0..1)
    hit = (np.abs(denom) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf)
    return np.minimum(t.min(axis=1), max_range)


def scan_to_sectors(ranges, angle_min, angle_increment, n_rays, max_range, range_min=0.3):
    """Real LaserScan -> the same n_rays sector minima the 2D sim produces (used by the ROS node)."""
    r = np.asarray(ranges, dtype=np.float64)
    r = np.where(np.isfinite(r) & (r >= range_min), r, max_range)
    ang = wrap_array(angle_min + np.arange(len(r)) * angle_increment)
    idx = np.floor((ang + math.pi) / (2 * math.pi / n_rays)).astype(int) % n_rays
    out = np.full(n_rays, max_range)
    np.minimum.at(out, idx, np.minimum(r, max_range))
    return out


def wrap_array(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class ParkingSim:
    """Kinematic bicycle car in the SignPark lot. Pure simulation; reward lives in env.py."""

    def __init__(self, cfg: SimConfig | None = None, car: CarParams | None = None, layout: Lot | None = None):
        self.cfg = cfg or SimConfig()
        self.car = car or load_car()
        self.layout = layout or load_layout()
        self.rng = random.Random()
        self.np_rng = np.random.default_rng()
        self.lidar_offset = float(self.car.lidar['xyz'][0])
        n = int(self.car.lidar['samples'])
        self.beam_inc = (self.cfg.lidar_angle_max - self.cfg.lidar_angle_min) / (n - 1)
        self.beams = self.cfg.lidar_angle_min + np.arange(n) * self.beam_inc
        self.state = CarState()
        self.ep: Episode | None = None
        self._pending = []        # delayed actions
        self.cmd_v = 0.0

    def seed(self, seed):
        self.rng.seed(seed)
        self.np_rng = np.random.default_rng(seed)

    # -- scenario ---------------------------------------------------------------

    def make_episode(self, geometry: str | None = None, spot_id: str | None = None,
                     sign_class: str | None = None, geometry_weights: dict | None = None) -> Episode:
        """Random lot occupancy + one free target spot with a parkable sign."""
        cfg, rng = self.cfg, self.rng
        lot = copy.deepcopy(self.layout)
        if spot_id:
            spot = lot.spot(spot_id)
        else:
            if geometry is None:
                w = geometry_weights or {'perpendicular': 1.0, 'parallel': 1.0, 'angled': 1.0}
                geoms = [g for g in w if w[g] > 0]
                geometry = rng.choices(geoms, weights=[w[g] for g in geoms])[0]
            spot = rng.choice([s for s in lot.spots if s.geometry == geometry])
        occ = rng.uniform(*cfg.occupancy)
        for s in lot.spots:
            s.occupied = (s is not spot) and rng.random() < occ
            s.sign_class = 'unknown'
        sign_class = sign_class or rng.choice(GEOMETRY_CLASSES[spot.geometry])
        return self.episode_for(lot, spot.id, sign_class, randomize=cfg.randomize)

    def episode_for(self, lot: Lot, spot_id: str, sign_class: str, randomize: bool = False) -> Episode:
        """Episode for a given lot (e.g. a Gazebo scenario loaded with load_scenario) - used by the
        ROS node at deploy time and by the Gazebo lidar check. The lot is used as is (no copy)."""
        cfg, rng = self.cfg, self.rng
        spot = lot.spot(spot_id)
        spot.sign_class = sign_class
        g = park_goal(spot, sign_class, self.car)

        rects = list(obstacles(lot))
        if randomize:
            ja, jc, jy = cfg.car_jitter
            out = []
            for (cx, cy, yaw, sx, sy, kind) in rects:
                if kind == 'car':
                    c, s = math.cos(yaw), math.sin(yaw)
                    a, b = rng.uniform(-ja, ja), rng.uniform(-jc, jc)
                    cx, cy = cx + c * a - s * b, cy + s * a + c * b
                    yaw += rng.uniform(-jy, jy)
                    sx += rng.uniform(-0.2, 0.2)
                    sy += rng.uniform(-0.1, 0.1)
                out.append((cx, cy, yaw, sx, sy, kind))
            rects = out
        ep = Episode(lot=lot, spot=spot, sign_class=sign_class, goal=np.array([g.x, g.y, g.yaw]),
                     obs_set=ObstacleSet(rects), segments=obstacle_segments(rects))
        if randomize:
            ep.steer_gain = rng.uniform(*cfg.steer_gain)
            ep.steer_rate = rng.uniform(*cfg.steer_rate_range)
            ep.accel_scale = rng.uniform(*cfg.accel_scale)
            ep.delay = rng.randint(0, cfg.max_delay_steps)
        else:
            ep.steer_rate = cfg.steer_rate
        return ep

    def reset(self, ep: Episode, state: CarState):
        self.ep = ep
        self.state = copy.copy(state)
        self.cmd_v = state.v
        self._pending = [np.zeros(2)] * ep.delay

    # -- dynamics -----------------------------------------------------------------

    def collides(self, x, y, yaw) -> bool:
        return self.ep.obs_set.collides(car_polygon(self.car, x, y, yaw))

    def step(self, action) -> bool:
        """Apply action (accel, steer) in [-1, 1]^2 for one policy step.
        Returns True if the car hit something (the car is then put back and stopped)."""
        cfg, ep, st, car = self.cfg, self.ep, self.state, self.car
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if ep.delay:
            self._pending.append(action)
            action = self._pending.pop(0)
        accel = action[0] * cfg.accel_max * ep.accel_scale
        steer_target = action[1] * car.max_steer
        h = cfg.dt / cfg.substeps
        prev = (st.x, st.y, st.yaw)
        for _ in range(cfg.substeps):
            # speed: commanded speed integrates the policy's acceleration (this is what the ROS node
            # sends as cmd_vel.linear.x; the Ackermann plugin follows it with its own accel limit)
            self.cmd_v = float(np.clip(self.cmd_v + accel * h, -cfg.v_max_reverse, cfg.v_max))
            st.v = self.cmd_v
            ds = float(np.clip(steer_target - st.steer, -ep.steer_rate * h, ep.steer_rate * h))
            st.steer = float(np.clip(st.steer + ds, -car.max_steer, car.max_steer))
            kappa = ep.steer_gain * math.tan(st.steer) / car.wheelbase
            # exact integration of a constant-curvature arc over the substep
            d = st.v * h
            if abs(kappa) < 1e-6:
                st.x += d * math.cos(st.yaw)
                st.y += d * math.sin(st.yaw)
            else:
                dyaw = d * kappa
                st.x += (math.sin(st.yaw + dyaw) - math.sin(st.yaw)) / kappa
                st.y += (math.cos(st.yaw) - math.cos(st.yaw + dyaw)) / kappa
                st.yaw = wrap(st.yaw + dyaw)
        if self.collides(st.x, st.y, st.yaw):
            st.x, st.y, st.yaw = prev
            st.v = self.cmd_v = 0.0
            return True
        return False

    # -- sensing --------------------------------------------------------------------

    def lidar(self, x=None, y=None, yaw=None, noise=True) -> np.ndarray:
        """n_rays sector minima (m) of the simulated 360-beam scan (same reduction as the real /scan)."""
        cfg, st = self.cfg, self.state
        x = st.x if x is None else x
        y = st.y if y is None else y
        yaw = st.yaw if yaw is None else yaw
        ox = x + self.lidar_offset * math.cos(yaw)
        oy = y + self.lidar_offset * math.sin(yaw)
        beams = cast_rays(ox, oy, self.beams + yaw, self.ep.segments, cfg.ray_max)
        d = scan_to_sectors(beams, cfg.lidar_angle_min, self.beam_inc, cfg.n_rays, cfg.ray_max, range_min=0.0)
        if noise and cfg.randomize:
            d = d + self.np_rng.normal(0.0, cfg.lidar_noise, d.shape)
            d = np.where(self.np_rng.random(d.shape) < cfg.lidar_dropout, cfg.ray_max, d)
        return np.clip(d, 0.0, cfg.ray_max)

    def pose_spot(self, noise=True):
        """Car pose in the spot frame (with odometry noise when randomizing)."""
        st, cfg = self.state, self.cfg
        x, y, yaw = st.x, st.y, st.yaw
        if noise and cfg.randomize:
            x += self.np_rng.normal(0, cfg.pose_noise[0])
            y += self.np_rng.normal(0, cfg.pose_noise[0])
            yaw += self.np_rng.normal(0, cfg.pose_noise[1])
        return to_spot_frame(self.ep.spot, x, y, yaw)

    def goal_spot(self):
        g = self.ep.goal
        return to_spot_frame(self.ep.spot, *g)

    def errors(self):
        """(position error m, heading error deg) of base_link vs. the goal - same as park_server."""
        st, g = self.state, self.ep.goal
        return math.hypot(st.x - g[0], st.y - g[1]), abs(math.degrees(wrap(st.yaw - g[2])))


def build_observation(cfg: SimConfig, car: CarParams, pose_spot, goal_spot, v, steer, rays):
    """The policy's observation dict. Shared by env.py (training) and the ROS node (deployment)."""
    return {
        'observation': np.concatenate([
            np.array([v / cfg.v_max, steer / car.max_steer], dtype=np.float32),
            (np.asarray(rays, dtype=np.float32) / cfg.ray_max),
        ]).astype(np.float32),
        'achieved_goal': goal_vector(*pose_spot, cfg.pos_scale),
        'desired_goal': goal_vector(*goal_spot, cfg.pos_scale),
    }


def action_to_command(action, cmd_v, steer, cfg: SimConfig, car: CarParams, dt=None, steer_rate=None):
    """Deployment helper: policy action -> (new commanded speed, new steering angle), mirroring
    ParkingSim.step() without the randomization. Convert with tracker.to_twist() for /cmd_vel."""
    dt = dt or cfg.dt
    steer_rate = steer_rate or cfg.steer_rate
    a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
    cmd_v = float(np.clip(cmd_v + a[0] * cfg.accel_max * dt, -cfg.v_max_reverse, cfg.v_max))
    target = a[1] * car.max_steer
    steer = float(np.clip(steer + np.clip(target - steer, -steer_rate * dt, steer_rate * dt),
                          -car.max_steer, car.max_steer))
    return cmd_v, steer
