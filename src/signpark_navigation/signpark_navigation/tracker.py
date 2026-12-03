"""Pure-pursuit path follower that can also drive in reverse.

The path is cut wherever the driving direction changes, each piece is followed with pure pursuit,
and the car stops briefly before changing direction. No ROS in here.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackerConfig:
    lookahead: float = 1.6
    lookahead_min: float = 0.8
    v_max: float = 1.2
    v_max_reverse: float = 0.7
    v_min: float = 0.25
    slow_dist: float = 2.0        # start slowing this far from a segment end
    end_tol: float = 0.12         # close enough to the segment end
    stop_time: float = 0.8        # s to stand still at a cusp
    heading_zone: float = 2.5     # m before the end where we start steering on heading too
    heading_gain: float = 1.0
    # 'auto' uses pure pursuit on long segments and the feedback law on short ones
    mode: str = 'auto'
    auto_switch_len: float = 5.0
    k_lat: float = 1.5            # feedback gains: lateral error, heading error
    k_head: float = 2.0


def _raw_segments(path):
    d = np.diff(path[:, :2], axis=0)
    dirs = np.sign(d[:, 0] * np.cos(path[:-1, 2]) + d[:, 1] * np.sin(path[:-1, 2]))
    dirs[dirs == 0] = 1
    segs, start = [], 0
    for i in range(1, len(dirs)):
        if dirs[i] != dirs[i - 1]:
            segs.append([path[start:i + 1], int(dirs[i - 1])])
            start = i
    segs.append([path[start:], int(dirs[-1])])
    return segs


def split_segments(path: np.ndarray, min_len: float = 0.4):
    """Split an (N, 3) path into [(points, direction)] at each change of direction. Tiny pieces
    left over by the smoother are merged into their neighbours."""
    if len(path) < 2:
        return []
    segs = _raw_segments(path)
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (pts, dr) in enumerate(segs):
            if path_length(pts) >= min_len:
                continue
            if 0 < i < len(segs) - 1 and segs[i - 1][1] == segs[i + 1][1]:
                segs[i - 1] = [np.vstack([segs[i - 1][0], segs[i + 1][0][1:]]), segs[i - 1][1]]
                del segs[i:i + 2]
            elif i == 0:
                segs[1][0] = np.vstack([pts[:1], segs[1][0][1:]]) if len(segs[1][0]) > 1 else segs[1][0]
                del segs[0]
            else:
                segs[i - 1][0] = np.vstack([segs[i - 1][0], pts[-1:]])
                del segs[i]
            changed = True
            break
    return [(pts, dr) for pts, dr in segs]


class SegmentFollower:
    def __init__(self, pts: np.ndarray, direction: int, car, cfg: TrackerConfig):
        self.dir = direction
        self.car, self.cfg = car, cfg
        # extend the path a little so the car still has something to aim at near the end
        end = pts[-1]
        ext = [end[:2] + direction * k * np.array([math.cos(end[2]), math.sin(end[2])])
               for k in np.arange(0.2, cfg.lookahead + 0.2, 0.2)]
        self.pts = np.vstack([pts[:, :2], ext]) if ext else pts[:, :2]
        self.yaws = np.concatenate([pts[:, 2], np.full(len(ext), end[2])])
        self.n_real = len(pts)
        self.end = end
        self.idx = 0
        self.mode = cfg.mode
        if self.mode == 'auto':
            self.mode = 'pure_pursuit' if path_length(pts) > cfg.auto_switch_len else 'feedback'

    def remaining(self, x, y):
        """How far the end still is, along the final heading (negative once we're past it)."""
        ex, ey, eyaw = self.end
        return self.dir * ((ex - x) * math.cos(eyaw) + (ey - y) * math.sin(eyaw))

    def step(self, x, y, yaw):
        """Returns (v, steer, done)."""
        cfg = self.cfg
        rem = self.remaining(x, y)
        if rem < cfg.end_tol and self.idx >= self.n_real - 5:
            return 0.0, 0.0, True
        # closest point, only looking forward
        win = self.pts[self.idx:min(self.idx + 60, len(self.pts))]
        self.idx += int(np.argmin(np.linalg.norm(win - [x, y], axis=1)))
        if self.mode == 'feedback':
            steer = self._feedback_steer(x, y, yaw)
            v_max = cfg.v_max if self.dir > 0 else cfg.v_max_reverse
            v = cfg.v_min + (v_max - cfg.v_min) * min(1.0, max(0.0, rem) / cfg.slow_dist)
            return self.dir * v, steer, False
        ld = max(cfg.lookahead_min, min(cfg.lookahead, abs(rem) + cfg.lookahead_min))
        j = self.idx
        while j < len(self.pts) - 1 and np.hypot(*(self.pts[j] - [x, y])) < ld:
            j += 1
        tx, ty = self.pts[j]
        c, s = math.cos(yaw), math.sin(yaw)
        lx = c * (tx - x) + s * (ty - y)
        ly = -s * (tx - x) + c * (ty - y)
        L2 = max(lx * lx + ly * ly, 1e-6)
        kappa = 2.0 * ly / L2
        steer = math.atan(self.car.wheelbase * kappa)
        # Near the end, steer on heading error as well. Pure pursuit alone arrives up to ~10 deg off.
        w = 1.0 - min(1.0, max(0.0, rem) / cfg.heading_zone)
        if w > 0:
            e = (self.yaws[min(self.idx + 2, len(self.yaws) - 1)] - yaw + math.pi) % (2 * math.pi) - math.pi
            steer += w * cfg.heading_gain * e * self.dir
        steer = max(-self.car.max_steer, min(self.car.max_steer, steer))
        v_max = cfg.v_max if self.dir > 0 else cfg.v_max_reverse
        v = cfg.v_min + (v_max - cfg.v_min) * min(1.0, max(0.0, rem) / cfg.slow_dist)
        return self.dir * v, steer, False


    def _curvature(self, i):
        """Signed curvature of the path, measured along the direction the car is driving."""
        n = len(self.yaws)
        a, b = max(0, i - 2), min(n - 1, i + 2)
        if b <= a:
            return 0.0
        ds = float(np.sum(np.linalg.norm(np.diff(self.pts[a:b + 1], axis=0), axis=1)))
        if ds < 1e-3:
            return 0.0
        dyaw = (self.yaws[b] - self.yaws[a] + math.pi) % (2 * math.pi) - math.pi
        return dyaw / (self.dir * ds)

    def _feedback_steer(self, x, y, yaw):
        i = min(self.idx, len(self.pts) - 2)
        px, py = self.pts[i]
        pyaw = self.yaws[i]
        # positive when the car is left of the path
        e = -math.sin(pyaw) * (x - px) + math.cos(pyaw) * (y - py)
        psi_des = pyaw - self.dir * math.atan(self.cfg.k_lat * e)
        err = (psi_des - yaw + math.pi) % (2 * math.pi) - math.pi
        kappa = self._curvature(i)
        steer = math.atan(self.car.wheelbase * kappa) + self.dir * self.cfg.k_head * err
        return max(-self.car.max_steer, min(self.car.max_steer, steer))


def to_twist(v, steer, wheelbase):
    """Convert (speed, steering angle) to the Twist the Ackermann plugin expects."""
    return v, v * math.tan(steer) / wheelbase


def path_length(path: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))) if len(path) > 1 else 0.0
