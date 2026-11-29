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
