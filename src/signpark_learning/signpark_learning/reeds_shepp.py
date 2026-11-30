"""Vectorized Reeds-Shepp distance (length of the shortest forward/reverse path with a bounded
turning radius, no obstacles).

Used as the distance in the RL reward instead of a Euclidean pose distance: a car cannot move
sideways, and for back-in, parallel and near-miss corrections the right path first moves *away*
from the goal, which a Euclidean reward punishes (the policy learns to stop next to the goal).
Along the optimal Reeds-Shepp path the distance shrinks by exactly the distance driven, so the
reward has no such traps (obstacles aside). Same car model as Nav2's Smac Hybrid-A* planner.

Formulas: Reeds & Shepp (1990), as implemented in OMPL's ReedsSheppStateSpace (path families
CSC, CCC, CCCC, CCSC, CCSCC with time-flip / reflection / backwards symmetries). Only the lengths
are computed, for numpy arrays of relative poses at once.
"""
from __future__ import annotations

import math

import numpy as np

_ZERO = 10 * np.finfo(float).eps
_PI = np.pi


def _mod2pi(x):
    """Wrap to (-pi, pi] like OMPL's mod2pi."""
    v = np.fmod(x, 2 * _PI)
    v = np.where(v < -_PI, v + 2 * _PI, v)
    return np.where(v > _PI, v - 2 * _PI, v)


def _polar(x, y):
    return np.sqrt(x * x + y * y), np.arctan2(y, x)


def _tau_omega(u, v, xi, eta, phi):
    delta = _mod2pi(u - v)
    a = np.sin(u) - np.sin(delta)
    b = np.cos(u) - np.cos(delta) - 1.0
    t1 = np.arctan2(eta * a - xi * b, xi * a + eta * b)
    t2 = 2.0 * (np.cos(delta) - np.cos(v) - np.cos(u)) + 3.0
    tau = np.where(t2 < 0, _mod2pi(t1 + _PI), _mod2pi(t1))
    omega = _mod2pi(tau - u + v - phi)
    return tau, omega


def _ok(length, mask):
    return np.where(mask, length, np.inf)


# --- base formulas: (x, y, phi) -> length (inf where the family has no solution) -------------------

def _lpsplp(x, y, phi):
    u, t = _polar(x - np.sin(phi), y - 1.0 + np.cos(phi))
    v = _mod2pi(phi - t)
    return _ok(np.abs(t) + np.abs(u) + np.abs(v), (t >= -_ZERO) & (v >= -_ZERO))


def _lpsprp(x, y, phi):
    u1, t1 = _polar(x + np.sin(phi), y - 1.0 - np.cos(phi))
    u1 = u1 * u1
    good = u1 >= 4.0
    u = np.sqrt(np.where(good, u1 - 4.0, 0.0))
    theta = np.arctan2(2.0, u)
    t = _mod2pi(t1 + theta)
    v = _mod2pi(t - phi)
    return _ok(np.abs(t) + np.abs(u) + np.abs(v), good & (t >= -_ZERO) & (v >= -_ZERO))


def _lprml(x, y, phi):
    xi, eta = x - np.sin(phi), y - 1.0 + np.cos(phi)
    u1, theta = _polar(xi, eta)
    good = u1 <= 4.0
    u = -2.0 * np.arcsin(np.clip(0.25 * u1, -1.0, 1.0))
    t = _mod2pi(theta + 0.5 * u + _PI)
    v = _mod2pi(phi - t + u)
    return _ok(np.abs(t) + np.abs(u) + np.abs(v), good & (t >= -_ZERO) & (u <= _ZERO))


def _lprupLumrm(x, y, phi):
    xi, eta = x + np.sin(phi), y - 1.0 - np.cos(phi)
    rho = 0.25 * (2.0 + np.sqrt(xi * xi + eta * eta))
    good = rho <= 1.0
    u = np.arccos(np.clip(rho, -1.0, 1.0))
    t, v = _tau_omega(u, -u, xi, eta, phi)
    return _ok(np.abs(t) + 2 * np.abs(u) + np.abs(v), good & (t >= -_ZERO) & (v <= _ZERO))


def _lprumlumrp(x, y, phi):
    xi, eta = x + np.sin(phi), y - 1.0 - np.cos(phi)
    rho = (20.0 - xi * xi - eta * eta) / 16.0
    good = (rho >= 0.0) & (rho <= 1.0)
    u = -np.arccos(np.clip(rho, -1.0, 1.0))
    good &= u >= -0.5 * _PI
    t, v = _tau_omega(u, u, xi, eta, phi)
    return _ok(np.abs(t) + 2 * np.abs(u) + np.abs(v), good & (t >= -_ZERO) & (v >= -_ZERO))


def _lprmsmlm(x, y, phi):
    xi, eta = x - np.sin(phi), y - 1.0 + np.cos(phi)
    rho, theta = _polar(xi, eta)
    good = rho >= 2.0
    r = np.sqrt(np.where(good, rho * rho - 4.0, 0.0))
    u = 2.0 - r
    t = _mod2pi(theta + np.arctan2(r, -2.0))
    v = _mod2pi(phi - 0.5 * _PI - t)
    return _ok(np.abs(t) + 0.5 * _PI + np.abs(u) + np.abs(v),
               good & (t >= -_ZERO) & (u <= _ZERO) & (v <= _ZERO))


def _lprmsmrm(x, y, phi):
    xi, eta = x + np.sin(phi), y - 1.0 - np.cos(phi)
    rho, theta = _polar(-eta, xi)
    good = rho >= 2.0
    t = theta
    u = 2.0 - rho
    v = _mod2pi(t + 0.5 * _PI - phi)
    return _ok(np.abs(t) + 0.5 * _PI + np.abs(u) + np.abs(v),
               good & (t >= -_ZERO) & (u <= _ZERO) & (v <= _ZERO))


def _lprmslmrp(x, y, phi):
    xi, eta = x + np.sin(phi), y - 1.0 - np.cos(phi)
    rho, _ = _polar(xi, eta)
    good = rho >= 2.0
    u = 4.0 - np.sqrt(np.where(good, rho * rho - 4.0, 0.0))
    good &= u <= _ZERO
    t = _mod2pi(np.arctan2((4.0 - u) * xi - 2.0 * eta, -2.0 * xi + (u - 4.0) * eta))
    v = _mod2pi(t - phi)
    return _ok(np.abs(t) + _PI + np.abs(u) + np.abs(v), good & (t >= -_ZERO) & (v >= -_ZERO))


def _four(f, x, y, phi):
    """Base formula + time-flip, reflection and both (OMPL's 4 symmetric variants)."""
    return np.minimum(np.minimum(f(x, y, phi), f(-x, y, -phi)),
                      np.minimum(f(x, -y, -phi), f(-x, -y, phi)))


def rs_length_unit(x, y, phi):
    """Shortest Reeds-Shepp length for goal (x, y, phi) relative to the start, turning radius 1."""
    x, y, phi = (np.asarray(a, dtype=np.float64) for a in (x, y, phi))
    xb = x * np.cos(phi) + y * np.sin(phi)      # 'backwards' variants of the CCC and CCSC families
    yb = x * np.sin(phi) - y * np.cos(phi)
    best = _four(_lpsplp, x, y, phi)                                   # CSC
    for f, args in ((_lpsprp, (x, y)), (_lprml, (x, y)), (_lprml, (xb, yb)),
                    (_lprupLumrm, (x, y)), (_lprumlumrp, (x, y)),       # CCCC
                    (_lprmsmlm, (x, y)), (_lprmsmrm, (x, y)),           # CCSC
                    (_lprmsmlm, (xb, yb)), (_lprmsmrm, (xb, yb)),
                    (_lprmslmrp, (x, y))):                              # CCSCC
        best = np.minimum(best, _four(f, *args, phi))
    return best


def relative_pose(x0, y0, yaw0, x1, y1, yaw1):
    """Pose 1 expressed in the frame of pose 0 (arrays broadcast)."""
    dx, dy = x1 - x0, y1 - y0
    c, s = np.cos(yaw0), np.sin(yaw0)
    return c * dx + s * dy, -s * dx + c * dy, np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0))


def rs_distance(x0, y0, yaw0, x1, y1, yaw1, radius):
    """Reeds-Shepp distance (m) between poses 0 and 1 (symmetric) for a minimum turning radius."""
    x, y, phi = relative_pose(x0, y0, yaw0, x1, y1, yaw1)
    return radius * rs_length_unit(x / radius, y / radius, phi)


# --- scalar version (env.step computes one reward per step: numpy's per-call overhead made the
# vectorized code ~0.9 ms per pose, more than the rest of the step). Same formulas, plain floats. ----

def _m2p(x):
    v = math.fmod(x, 2 * math.pi)
    if v < -math.pi:
        v += 2 * math.pi
    elif v > math.pi:
        v -= 2 * math.pi
    return v


def _tau_omega_s(u, v, xi, eta, phi):
    delta = _m2p(u - v)
    a = math.sin(u) - math.sin(delta)
    b = math.cos(u) - math.cos(delta) - 1.0
    t1 = math.atan2(eta * a - xi * b, xi * a + eta * b)
    t2 = 2.0 * (math.cos(delta) - math.cos(v) - math.cos(u)) + 3.0
    tau = _m2p(t1 + math.pi) if t2 < 0 else _m2p(t1)
    return tau, _m2p(tau - u + v - phi)


def _s_lpsplp(x, y, phi):
    xi, eta = x - math.sin(phi), y - 1.0 + math.cos(phi)
    u, t = math.hypot(xi, eta), math.atan2(eta, xi)
    v = _m2p(phi - t)
    return abs(t) + abs(u) + abs(v) if t >= -_ZERO and v >= -_ZERO else math.inf


def _s_lpsprp(x, y, phi):
    xi, eta = x + math.sin(phi), y - 1.0 - math.cos(phi)
    u1, t1 = xi * xi + eta * eta, math.atan2(eta, xi)
    if u1 < 4.0:
        return math.inf
    u = math.sqrt(u1 - 4.0)
    t = _m2p(t1 + math.atan2(2.0, u))
    v = _m2p(t - phi)
    return abs(t) + abs(u) + abs(v) if t >= -_ZERO and v >= -_ZERO else math.inf


def _s_lprml(x, y, phi):
    xi, eta = x - math.sin(phi), y - 1.0 + math.cos(phi)
    u1, theta = math.hypot(xi, eta), math.atan2(eta, xi)
    if u1 > 4.0:
        return math.inf
    u = -2.0 * math.asin(min(1.0, 0.25 * u1))
    t = _m2p(theta + 0.5 * u + math.pi)
    v = _m2p(phi - t + u)
    return abs(t) + abs(u) + abs(v) if t >= -_ZERO and u <= _ZERO else math.inf


def _s_lprupLumrm(x, y, phi):
    xi, eta = x + math.sin(phi), y - 1.0 - math.cos(phi)
    rho = 0.25 * (2.0 + math.hypot(xi, eta))
    if rho > 1.0:
        return math.inf
    u = math.acos(rho)
    t, v = _tau_omega_s(u, -u, xi, eta, phi)
    return abs(t) + 2 * abs(u) + abs(v) if t >= -_ZERO and v <= _ZERO else math.inf


def _s_lprumlumrp(x, y, phi):
    xi, eta = x + math.sin(phi), y - 1.0 - math.cos(phi)
    rho = (20.0 - xi * xi - eta * eta) / 16.0
    if rho < 0.0 or rho > 1.0:
        return math.inf
    u = -math.acos(rho)
    if u < -0.5 * math.pi:
        return math.inf
    t, v = _tau_omega_s(u, u, xi, eta, phi)
    return abs(t) + 2 * abs(u) + abs(v) if t >= -_ZERO and v >= -_ZERO else math.inf


def _s_lprmsmlm(x, y, phi):
    xi, eta = x - math.sin(phi), y - 1.0 + math.cos(phi)
    rho, theta = math.hypot(xi, eta), math.atan2(eta, xi)
    if rho < 2.0:
        return math.inf
    r = math.sqrt(rho * rho - 4.0)
    u = 2.0 - r
    t = _m2p(theta + math.atan2(r, -2.0))
    v = _m2p(phi - 0.5 * math.pi - t)
    ok = t >= -_ZERO and u <= _ZERO and v <= _ZERO
    return abs(t) + 0.5 * math.pi + abs(u) + abs(v) if ok else math.inf


def _s_lprmsmrm(x, y, phi):
    xi, eta = x + math.sin(phi), y - 1.0 - math.cos(phi)
    rho, theta = math.hypot(-eta, xi), math.atan2(xi, -eta)
    if rho < 2.0:
        return math.inf
    t = theta
    u = 2.0 - rho
    v = _m2p(t + 0.5 * math.pi - phi)
    ok = t >= -_ZERO and u <= _ZERO and v <= _ZERO
    return abs(t) + 0.5 * math.pi + abs(u) + abs(v) if ok else math.inf


def _s_lprmslmrp(x, y, phi):
    xi, eta = x + math.sin(phi), y - 1.0 - math.cos(phi)
    rho = math.hypot(xi, eta)
    if rho < 2.0:
        return math.inf
    u = 4.0 - math.sqrt(rho * rho - 4.0)
    if u > _ZERO:
        return math.inf
    t = _m2p(math.atan2((4.0 - u) * xi - 2.0 * eta, -2.0 * xi + (u - 4.0) * eta))
    v = _m2p(t - phi)
    return abs(t) + math.pi + abs(u) + abs(v) if t >= -_ZERO and v >= -_ZERO else math.inf


def _s_four(f, x, y, phi):
    return min(f(x, y, phi), f(-x, y, -phi), f(x, -y, -phi), f(-x, -y, phi))


def rs_length_unit_scalar(x, y, phi):
    """rs_length_unit() for one pose (plain floats, ~20x faster than the array version on one pose)."""
    x, y, phi = float(x), float(y), float(phi)
    c, s = math.cos(phi), math.sin(phi)
    xb, yb = x * c + y * s, x * s - y * c
    return min(_s_four(_s_lpsplp, x, y, phi), _s_four(_s_lpsprp, x, y, phi),
               _s_four(_s_lprml, x, y, phi), _s_four(_s_lprml, xb, yb, phi),
               _s_four(_s_lprupLumrm, x, y, phi), _s_four(_s_lprumlumrp, x, y, phi),
               _s_four(_s_lprmsmlm, x, y, phi), _s_four(_s_lprmsmrm, x, y, phi),
               _s_four(_s_lprmsmlm, xb, yb, phi), _s_four(_s_lprmsmrm, xb, yb, phi),
               _s_four(_s_lprmslmrp, x, y, phi))
