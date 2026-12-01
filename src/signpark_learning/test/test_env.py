"""Checks for the 2D parking environment (run: python -m pytest src/signpark_learning/test -q)."""
import math

import numpy as np
import pytest

from signpark_gazebo.collision import car_polygon
from signpark_learning.env import MAX_LEVEL, ParkingEnv
from signpark_learning.sim import (CarState, ParkingSim, SimConfig, cast_rays, obstacle_segments,
                                   scan_to_sectors, sector_angles, to_spot_frame, from_spot_frame)
from signpark_navigation.maneuver import wrap

CASES = [('perpendicular', 'head_in'), ('perpendicular', 'back_in'), ('parallel', 'parallel'), ('angled', 'angled')]


def det_sim(seed=0):
    sim = ParkingSim(SimConfig(randomize=False))
    sim.seed(seed)
    return sim


# -- dynamics ---------------------------------------------------------------------------

def test_turning_circle_matches_min_radius():
    sim = det_sim()
    sim.cfg.substeps = 10
    ep = sim.make_episode(geometry='perpendicular')
    ep.obs_set.collides = lambda poly: False       # open space
    sim.reset(ep, CarState(0, 0, 0, 0.5, sim.car.max_steer))
    sim.cmd_v = 0.5
    pts = []
    for _ in range(400):
        sim.step([0.0, 1.0])
        pts.append((sim.state.x, sim.state.y))
    pts = np.array(pts)
    r_expected = sim.car.min_turning_radius
    # circle center is at (0, R) for a left turn from the origin heading +x
    r = np.linalg.norm(pts - np.array([0.0, r_expected]), axis=1)
    assert np.allclose(r, r_expected, atol=0.02)


def test_speed_and_steer_limits():
    sim = det_sim()
    ep = sim.make_episode(geometry='perpendicular')
    ep.obs_set.collides = lambda poly: False
    sim.reset(ep, CarState(0, 0, 0, 0, 0))
    for _ in range(100):
        sim.step([1.0, 1.0])
    assert sim.state.v == pytest.approx(sim.cfg.v_max)
    assert sim.state.steer == pytest.approx(sim.car.max_steer)
    for _ in range(100):
        sim.step([-1.0, -1.0])
    assert sim.state.v == pytest.approx(-sim.cfg.v_max_reverse)
    assert sim.state.steer == pytest.approx(-sim.car.max_steer)


def test_frames_roundtrip():
    sim = det_sim()
    for s in sim.layout.spots:
        x, y, yaw = 3.0, -2.0, 0.7
        back = from_spot_frame(s, *to_spot_frame(s, x, y, yaw))
        assert np.allclose(back, (x, y, yaw))


# -- geometry ----------------------------------------------------------------------------

@pytest.mark.parametrize('randomize', [False, True])
def test_goal_poses_are_collision_free(randomize):
    sim = ParkingSim(SimConfig(randomize=randomize))
    sim.seed(1)
    for _ in range(60):
        for geom, cls in CASES:
            ep = sim.make_episode(geometry=geom, sign_class=cls)
            sim.ep = ep
            assert not sim.collides(*ep.goal), (ep.spot.id, cls)


def test_occupied_spot_collides():
    sim = det_sim(3)
    ep = sim.make_episode(geometry='perpendicular', spot_id='P05', sign_class='head_in')
    sim.ep = ep
    occupied = [s for s in ep.lot.spots if s.occupied]
    assert occupied
    s = occupied[0]
    g = (s.cx - sim.car.center_offset * math.cos(s.yaw), s.cy - sim.car.center_offset * math.sin(s.yaw), s.yaw)
    assert sim.collides(*g)


def test_cast_rays_square():
    segs = obstacle_segments([(0, 0, 0, 4, 4, 'wall')])   # square from -2..2
    d = cast_rays(0, 0, np.array([0, math.pi / 2, math.pi, -math.pi / 2, math.pi / 4]), segs, 10.0)
    assert np.allclose(d, [2, 2, 2, 2, 2 * math.sqrt(2)])
    assert cast_rays(5, 5, np.array([0.0]), segs, 10.0)[0] == 10.0


def test_lidar_does_not_see_the_curb():
    sim = det_sim()
    ep = sim.make_episode(spot_id='L02', sign_class='parallel')
    sim.reset(ep, CarState(*ep.goal, 0, 0))
    rays = sim.lidar(noise=False)
    # sectors pointing back-right (-115 / -125 deg in base_link) cross the curb ~1.5 m away, but the
    # curb is invisible, so they see past it. (Straight right, -90 deg, is the spot's sign post.)
    ang = np.degrees(sector_angles(sim.cfg.n_rays))
    for a in (-115, -125):
        assert rays[np.argmin(np.abs(ang - a))] > 3.0
    assert 'curb' in [r[5] for r in ep.obs_set.rects]
    # yet the footprint does collide with the curb if pushed 1 m to the right
    x, y, yaw = ep.goal
    assert sim.collides(x + math.sin(yaw) * 1.0, y - math.cos(yaw) * 1.0, yaw)


def test_scan_to_sectors_matches_sim_lidar():
    """A Gazebo-like scan (360 beams over -3.14159..3.14159) reduced by scan_to_sectors() - what the ROS
    node will do with the real /scan - equals the sim's own lidar observation."""
    sim = det_sim(2)
    ep = sim.make_episode(spot_id='P04', sign_class='head_in')
    sim.reset(ep, CarState(-2.0, 0.0, 0.1, 0, 0))
    st = sim.state
    ox, oy = st.x + sim.lidar_offset * math.cos(st.yaw), st.y + sim.lidar_offset * math.sin(st.yaw)
    inc = (3.14159 * 2) / 359
    beams = -3.14159 + np.arange(360) * inc
    scan = cast_rays(ox, oy, beams + st.yaw, ep.segments, 25.0)
    sectors = scan_to_sectors(scan, -3.14159, inc, sim.cfg.n_rays, sim.cfg.ray_max)
    assert np.allclose(sectors, sim.lidar(noise=False), atol=1e-6)


def test_lidar_sees_thin_sign_pole():
    sim = det_sim()
    ep = sim.make_episode(spot_id='P04', sign_class='head_in')
    s = ep.spot
    # car in the aisle, the P04 pole straight ahead of the lidar at ~4 m
    lx, ly = s.sign_x, s.sign_y - 4.0
    sim.reset(ep, CarState(lx - sim.lidar_offset * 0.0, ly - sim.lidar_offset, math.pi / 2, 0, 0))
    rays = sim.lidar(noise=False)
    ahead = np.argmin(np.abs(sector_angles(sim.cfg.n_rays)))   # sectors at -5 / +5 deg
    assert min(rays[ahead], rays[ahead - 1]) == pytest.approx(4.0 - 0.06, abs=0.05)


# -- env ----------------------------------------------------------------------------------

@pytest.mark.parametrize('level', range(MAX_LEVEL + 1))
def test_reset_all_levels(level):
    env = ParkingEnv(level=level, seed=level)
    for i in range(40):
        geom, cls = CASES[i % 4]
        obs, _ = env.reset(options={'geometry': geom, 'sign_class': cls, 'level': level})
        assert env.observation_space.contains(obs)
        assert not env.sim.collides(env.sim.state.x, env.sim.state.y, env.sim.state.yaw)
        assert obs['observation'][2:].min() >= 0 and obs['observation'][2:].max() <= 1


def test_desired_goal_encodes_sign():
    env = ParkingEnv(cfg=SimConfig(randomize=False), seed=0)
    head = env.reset(options={'spot_id': 'P04', 'sign_class': 'head_in'})[0]['desired_goal']
    back = env.reset(options={'spot_id': 'P04', 'sign_class': 'back_in'})[0]['desired_goal']
    assert head[2] == pytest.approx(1.0) and back[2] == pytest.approx(-1.0)   # cos(yaw): 0 vs pi
    off = env.car.center_offset / env.cfg.pos_scale
    assert head[0] == pytest.approx(-off) and back[0] == pytest.approx(off)


def _straight_in(env, sign_class, spot_id='P04', dist=3.0):
    """Start `dist` m outside the goal on the spot axis and drive straight in (scripted)."""
    obs, _ = env.reset(options={'spot_id': spot_id, 'sign_class': sign_class, 'level': 0})
    gx, gy, gyaw = env.sim.ep.goal
    d = 1.0 if sign_class == 'head_in' else -1.0           # forwards in / reverse in
    sx, sy = gx - d * dist * math.cos(gyaw), gy - d * dist * math.sin(gyaw)
    env.reset(options={'spot_id': spot_id, 'sign_class': sign_class, 'start': (sx, sy, gyaw)})
    for _ in range(env.cfg.max_steps):
        st = env.sim.state
        rem = (gx - st.x) * math.cos(gyaw) + (gy - st.y) * math.sin(gyaw)   # signed distance to go
        v_des = float(np.clip(0.8 * rem, -0.5, 0.5))
        a = float(np.clip((v_des - st.v) / (env.cfg.accel_max * env.cfg.dt), -1, 1))
        obs, r, term, trunc, info = env.step([a, 0.0])
        if term or trunc:
            return info
    return info


@pytest.mark.parametrize('cls', ['head_in', 'back_in'])
def test_scripted_straight_in_succeeds(cls):
    env = ParkingEnv(cfg=SimConfig(randomize=False), seed=0)
    info = _straight_in(env, cls)
    assert info['is_success'], info['episode_stats']
    assert info['episode_stats']['collisions'] == 0


def test_wrong_way_is_not_success():
    """Driving head-in into a back-in spot ends with the heading 180 deg off -> no success."""
    env = ParkingEnv(cfg=SimConfig(randomize=False), seed=0)
    env.reset(options={'spot_id': 'P04', 'sign_class': 'back_in', 'level': 0})
    g = env.sim.ep.goal
    env.reset(options={'spot_id': 'P04', 'sign_class': 'back_in', 'start': (g[0], g[1], wrap(g[2] + math.pi))})
    for _ in range(20):
        _, _, term, _, info = env.step([0.0, 0.0])
        assert not info['is_success']


def test_collision_bumps_back_and_penalizes():
    env = ParkingEnv(cfg=SimConfig(randomize=False), seed=0)
    env.reset(options={'spot_id': 'P04', 'sign_class': 'head_in', 'level': 0})
    g = env.sim.ep.goal
    env.reset(options={'spot_id': 'P04', 'sign_class': 'head_in', 'start': tuple(g)})
    hit = None
    for _ in range(100):  # drive forward into the wall / sign post at the end of the spot
        _, r, _, _, info = env.step([1.0, 0.0])
        if info['collision']:
            hit = r
            break
    assert hit is not None and hit < -env.collision_penalty + 0.01
    assert env.sim.state.v == 0.0
    assert not env.sim.collides(env.sim.state.x, env.sim.state.y, env.sim.state.yaw)


def test_compute_reward_vectorized_matches_step():
    env = ParkingEnv(seed=4)
    ach, des, infos, rewards = [], [], [], []
    env.reset(options={'level': 1})
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
        ach.append(obs['achieved_goal'])
        des.append(obs['desired_goal'])
        infos.append(info)
        rewards.append(r)
        if term or trunc:
            env.reset(options={'level': 1})
    batch = env.compute_reward(np.array(ach), np.array(des), np.array(infos))
    assert batch.shape == (300,)
    assert np.allclose(batch, rewards, atol=1e-5)
    # HER relabelling: achieved == desired is a success (if slow) and gets the best reward
    same = env.compute_reward(np.array(ach), np.array(ach), np.array([{'speed': 0.0}] * 300))
    assert np.allclose(same, env.success_reward)


def test_seeding_is_deterministic():
    a = ParkingEnv(seed=7).reset(seed=7)[0]
    b = ParkingEnv(seed=7).reset(seed=7)[0]
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_gymnasium_and_sb3_env_checkers():
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check
    gym_check(ParkingEnv(seed=0), skip_render_check=True)
    sb3_check(ParkingEnv(seed=0), warn=True)


def test_low_levels_start_outside_the_spot_on_the_way_in():
    """Level 0-2 starts are backed out along the way in, never sideways-offset inside the spot."""
    from signpark_learning.env import APPROACH_LEVELS
    env = ParkingEnv(cfg=SimConfig(randomize=False), seed=5)
    for level in range(3):
        for geom, cls in CASES:
            if geom == 'parallel':
                continue
            (d0, d1), r2, ry = APPROACH_LEVELS[geom][level]
            for _ in range(15):
                env.reset(options={'geometry': geom, 'sign_class': cls, 'level': level})
                xs, ys, yaws = env.sim.pose_spot(noise=False)
                gx, gy, gyaw = env.sim.goal_spot()
                assert d0 - 1e-6 <= gx - xs <= d1 + 1e-6 and abs(ys - gy) <= r2 + 1e-6
                assert abs(math.degrees(wrap(yaws - gyaw))) <= ry + 1e-6


def test_parallel_starts_lie_on_an_exit_path():
    """Parallel level 0-2 starts: out on the aisle side, distance from the goal growing with the level,
    and reachable (the exit path itself was collision-checked)."""
    env = ParkingEnv(cfg=SimConfig(randomize=True), seed=6)
    med = []
    for level in range(3):
        d = []
        for _ in range(40):
            env.reset(options={'geometry': 'parallel', 'sign_class': 'parallel', 'level': level})
            xs, ys, yaws = env.sim.pose_spot(noise=False)
            gx, gy, gyaw = env.sim.goal_spot()
            assert ys - gy > -0.15                      # not towards the curb
            assert abs(math.degrees(wrap(yaws - gyaw))) < 60
            d.append(math.hypot(xs - gx, ys - gy))
        med.append(np.median(d))
    assert med[0] < med[1] < med[2]


# --- Reeds-Shepp reward ---------------------------------------------------------------------------

def test_reeds_shepp_known_lengths():
    from signpark_learning.reeds_shepp import rs_distance
    r = 3.95
    assert np.isclose(rs_distance(0, 0, 0, 5, 0, 0, r), 5.0)
    assert np.isclose(rs_distance(0, 0, 0, -5, 0, 0, r), 5.0)            # reversing is allowed
    a = 0.7
    assert np.isclose(rs_distance(0, 0, 0, r * np.sin(a), r * (1 - np.cos(a)), a, r), r * a)
    assert rs_distance(0, 0, 0, 0, 0.3, 0, r) > 2.0                       # no sideways moves


def test_reeds_shepp_is_the_cost_to_go():
    """Bellman check on random poses: no short move of length eps lowers the distance by more than
    eps, and some move lowers it by ~eps (= the distance is the true kinematic cost-to-go, so the
    reward has no local optimum away from the goal)."""
    from signpark_learning.reeds_shepp import rs_distance
    r, eps, n = 3.95, 0.05, 1500
    rng = np.random.default_rng(0)
    x, y, th = rng.uniform(-12, 12, n), rng.uniform(-12, 12, n), rng.uniform(-np.pi, np.pi, n)
    d = rs_distance(x, y, th, 0, 0, 0, r)
    assert np.all(np.isfinite(d)) and np.all(d >= np.hypot(x, y) - 1e-9)
    best = np.full(n, np.inf)
    for k in (-1 / r, 0.0, 1 / r):
        for s in (eps, -eps):
            if k == 0:
                x1, y1, th1 = x + s * np.cos(th), y + s * np.sin(th), th
            else:
                th1 = th + k * s
                x1, y1 = x + (np.sin(th1) - np.sin(th)) / k, y - (np.cos(th1) - np.cos(th)) / k
            d1 = rs_distance(x1, y1, th1, 0, 0, 0, r)
            assert np.all(d1 >= d - eps - 1e-6)
            best = np.minimum(best, d1)
    assert np.all(d - best >= eps - 2e-3)


def test_rs_reward_punishes_near_misses():
    """The her_v1-v3 trap: a car next to the goal but 0.3 m off sideways must look far from it."""
    from signpark_learning.sim import goal_vector
    env = ParkingEnv(seed=0)
    sc = env.cfg.pos_scale
    goal = goal_vector(0.0, 0.0, 0.0, sc)
    inside = env.rs_to_goal(goal_vector(0.08, -0.1, math.radians(2), sc), goal)
    near_miss = env.rs_to_goal(goal_vector(0.0, 0.3, 0.0, sc), goal)
    backed_out = env.rs_to_goal(goal_vector(-3.0, 0.0, 0.0, sc), goal)   # aligned, 3 m out of the spot
    assert inside == 0.0
    assert near_miss > 1.0                     # Euclidean: 0.3 m
    assert backed_out < near_miss + 3.0        # backing out to re-enter is not a big detour
    legacy = ParkingEnv(seed=0, reward_mode='highway')
    assert legacy.collision_penalty == 2.0 and legacy.success_reward == 1.0


def test_rl_handoff_poses_are_free_and_in_training_range():
    """The planner -> policy handoff (park_server 'rl_handoff') must be collision free and look like
    the curriculum's level-2 starts the policies were trained on."""
    from signpark_learning.sim import to_spot_frame
    from signpark_navigation.maneuver import ParkGoal, rl_handoff_path
    env = ParkingEnv(cfg=SimConfig(randomize=False), seed=3)
    for geom, cls in [('perpendicular', 'head_in'), ('perpendicular', 'back_in'), ('angled', 'angled'),
                      ('parallel', 'parallel')]:
        env.reset(options={'geometry': geom, 'sign_class': cls, 'level': 0})
        ep = env.sim.ep
        path = rl_handoff_path(ep.spot, ParkGoal(*ep.goal, cls, '', geom), env.car)
        assert not any(env.sim.collides(*q) for q in path[1:])
        hx, hy, hyaw = path[-1]
        if geom != 'parallel':
            gx, gy, _ = to_spot_frame(ep.spot, *ep.goal)
            sx, sy, _ = to_spot_frame(ep.spot, hx, hy, hyaw)
            assert math.isclose(gx - sx, 4.0, abs_tol=0.06) and abs(sy - gy) < 1e-6   # 4 m out, centered
            assert math.isclose(hyaw, ep.goal[2], abs_tol=1e-6)


def test_lidar_spot_occupancy_matches_scenario():
    """lot_map's lidar occupancy estimate (signpark_perception.occupancy), fed with the 2D sim's
    Gazebo-equivalent scans from poses along the aisles, must match the scenario for every spot."""
    from signpark_gazebo.collision import ObstacleSet, car_polygon
    from signpark_gazebo.lot import load_layout, make_scenario
    from signpark_gazebo.world_gen import obstacles
    from signpark_perception.occupancy import OccupancyMap
    sim = ParkingSim(SimConfig(randomize=False))
    beams = -math.pi + np.arange(360) * (2 * math.pi / 360)
    for seed in (1, 2):
        lot = make_scenario(load_layout(), seed)
        rects = list(obstacles(lot))
        segs, obs = obstacle_segments(rects), ObstacleSet(rects)
        om, b = OccupancyMap(), lot.bounds
        for y in np.linspace(b['ymin'] + 3, b['ymax'] - 3, 6):
            for x in np.linspace(b['xmin'] + 3, b['xmax'] - 3, 14):
                if obs.collides(car_polygon(sim.car, x, y, 0.0)):
                    continue
                ox, oy = x + 1.35, y
                r = cast_rays(ox, oy, beams, segs, 25.0)
                om.update(lot.spots, ox, oy, beams, np.where(r >= 25.0, np.inf, r))
        for s in lot.spots:
            assert om.state(s.id) == ('occupied' if s.occupied else 'free'), (seed, s.id)


def test_scenarios_do_not_depend_on_sign_images():
    """Adding sign photos must not change a seed's signs or occupancy (all recorded results
    E2/E3/E4 and the RL comparison use seeds 1-3 as generated with 3 placeholders per class)."""
    from signpark_gazebo.lot import load_layout, make_scenario
    expected = {
        1: 'P01:headX P02:back P03:headX P04:head P05:back P06:head P07:headX P08:headX P09:no_pX '
           'P10:back L01:para L02:paraX L03:para A01:angl A02:angl A03:no_p A04:no_p A05:no_p',
        2: 'P01:no_pX P02:head P03:backX P04:head P05:head P06:no_p P07:back P08:no_p P09:no_p '
           'P10:no_p L01:paraX L02:para L03:no_p A01:no_p A02:angl A03:anglX A04:angl A05:angl',
        3: 'P01:headX P02:no_p P03:head P04:backX P05:no_p P06:back P07:headX P08:no_p P09:backX '
           'P10:no_p L01:para L02:para L03:no_p A01:angl A02:angl A03:angl A04:angl A05:no_p',
    }
    for seed, want in expected.items():
        lot = make_scenario(load_layout(), seed)
        got = ' '.join(f"{s.id}:{s.sign_class[:4]}{'X' if s.occupied else ''}" for s in lot.spots)
        assert got == want, seed
