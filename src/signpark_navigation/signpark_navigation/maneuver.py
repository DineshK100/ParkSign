"""What each sign means for the car: where to stop and which way to face."""
import math
from dataclasses import dataclass

PARKABLE = ('head_in', 'back_in', 'parallel', 'angled')


@dataclass
class ParkGoal:
    x: float
    y: float
    yaw: float
    sign_class: str
    description: str
    geometry: str = ''


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def default_class(geometry: str) -> str:
    """What a sign-blind car would do: the obvious maneuver for the spot's shape (E3 baseline)."""
    return {'perpendicular': 'head_in', 'parallel': 'parallel', 'angled': 'angled'}[geometry]


def park_goal(spot, sign_class: str, car) -> ParkGoal:
    """Goal pose for a spot and sign. The middle of the car ends up on the middle of the spot."""
    if sign_class not in PARKABLE:
        raise ValueError(f'cannot park in a spot marked {sign_class!r}')
    yaw = spot.yaw + (math.pi if sign_class == 'back_in' else 0.0)
    yaw = wrap(yaw)
    d = car.center_offset
    x = spot.cx - d * math.cos(yaw)
    y = spot.cy - d * math.sin(yaw)
    desc = {
        'head_in': 'drive in forwards',
        'back_in': 'reverse into the spot (nose out)',
        'parallel': 'parallel park along the curb',
        'angled': 'pull into the angled spot',
    }[sign_class]
    return ParkGoal(x, y, yaw, sign_class, desc, spot.geometry)


def heading_error_deg(yaw, goal_yaw):
    return abs(math.degrees(wrap(yaw - goal_yaw)))


def complies(final_yaw, spot, sign_class, tol_deg=30.0) -> bool:
    """Is the car facing the way the sign asks (e.g. nose out for back-in)?"""
    req = wrap(spot.yaw + (math.pi if sign_class == 'back_in' else 0.0))
    return heading_error_deg(final_yaw, req) <= tol_deg


def rl_handoff_path(spot, goal: ParkGoal, car, distance=4.0, parallel_length=3.0, ds=0.05):
    """Where the planner hands the car over to the RL policy in rl_handoff, plus the path from the
    goal out to that point (so it can be collision-checked). These match the training starts the
    policy handles well: backed straight out by `distance` m for perpendicular and angled spots, and
    `parallel_length` m along an exit path for parallel ones. For parallel the policy was only
    reliable close to the spot (100% at 3 m, much worse further out), so the planner does most of
    that maneuver. Returns [(x, y, yaw)] ending at the hand-off pose."""
    if spot.geometry == 'parallel':
        k = 0.9 * car.max_steer
        plan = [(-1, 0.0, 0.5), (1, k, 2.5), (1, -k, 2.5), (1, 0.0, 3.0)]
    else:
        plan = [(-1 if goal.sign_class != 'back_in' else 1, 0.0, distance)]
        parallel_length = distance
    x, y, yaw = goal.x, goal.y, goal.yaw
    out, s = [(x, y, yaw)], 0.0
    for direction, steer, length in plan:
        kappa = math.tan(steer) / car.wheelbase
        for _ in range(int(round(length / ds))):
            d = direction * ds
            if abs(kappa) < 1e-9:
                x, y = x + d * math.cos(yaw), y + d * math.sin(yaw)
            else:
                nyaw = yaw + d * kappa
                x += (math.sin(nyaw) - math.sin(yaw)) / kappa
                y += (math.cos(yaw) - math.cos(nyaw)) / kappa
                yaw = nyaw
            s += ds
            out.append((x, y, wrap(yaw)))
            if s >= parallel_length - 1e-9:
                return out
    return out
