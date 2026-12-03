"""Which spots are taken, from the lidar. Plain numpy, used by lot_map.

Every scan votes on every spot:
  occupied  enough hits inside the spot (shrunk a little so neighbours, the sign post and the
            curb don't count)
  free      no hits inside, and a couple of beams went straight through the middle of the spot
  no vote   out of range, or hidden behind other cars
Votes add up per spot (capped), and once the score is high or low enough we call it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class OccupancyConfig:
    margin_long: float = 0.25      # m trimmed off each end of the spot
    margin_lat: float = 0.30       # m trimmed off each side
    core_long: float = 1.0         # half size of the middle area a "free" beam has to cross (m)
    core_lat: float = 0.5
    min_hits: int = 4
    min_free_rays: int = 2
    max_range: float = 15.0        # m, ignore anything further away
    ray_step: float = 0.1          # m, step along a beam for the free test
    clamp: int = 6
    decide: int = 2


@dataclass
class SpotOccupancy:
    score: int = 0
    scans: int = 0

    def state(self, decide):
        if self.score >= decide:
            return 'occupied'
        if self.score <= -decide:
            return 'free'
        return 'unknown'


def _in_rect(px, py, cx, cy, yaw, half_l, half_w):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - cx, py - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= half_l) & (np.abs(v) <= half_w)


def scan_votes(spots, ox, oy, angles, ranges, cfg: OccupancyConfig, range_min=0.3):
    """Votes from one scan: {spot_id: +1 occupied, -1 free, 0 no idea}.
    spots: objects with id, cx, cy, yaw, length, width. (ox, oy): lidar position (map frame);
    angles: beam angles in the map frame; ranges: measured ranges (inf / nan / > max = no return)."""
    r = np.asarray(ranges, dtype=np.float64)
    hit = np.isfinite(r) & (r >= range_min) & (r < cfg.max_range)
    rr = np.where(hit, r, cfg.max_range)
    ca, sa = np.cos(angles), np.sin(angles)
    hx, hy = ox + rr[hit] * ca[hit], oy + rr[hit] * sa[hit]
    # points along each beam, stopping just short of whatever it hit
    steps = np.arange(cfg.ray_step, cfg.max_range, cfg.ray_step)
    along = steps[None, :] < (rr[:, None] - 0.3)
    sx = ox + steps[None, :] * ca[:, None]
    sy = oy + steps[None, :] * sa[:, None]
    votes = {}
    for sp in spots:
        if math.hypot(sp.cx - ox, sp.cy - oy) > cfg.max_range - sp.length / 2:
            votes[sp.id] = 0
            continue
        hl, hw = sp.length / 2 - cfg.margin_long, sp.width / 2 - cfg.margin_lat
        n_hits = int(np.count_nonzero(_in_rect(hx, hy, sp.cx, sp.cy, sp.yaw, hl, hw)))
        if n_hits >= cfg.min_hits:
            votes[sp.id] = 1
            continue
        core = _in_rect(sx, sy, sp.cx, sp.cy, sp.yaw, cfg.core_long, cfg.core_lat) & along
        n_free = int(np.count_nonzero(core.any(axis=1)))
        votes[sp.id] = -1 if (n_hits == 0 and n_free >= cfg.min_free_rays) else 0
    return votes


@dataclass
class OccupancyMap:
    cfg: OccupancyConfig = field(default_factory=OccupancyConfig)
    spots: dict = field(default_factory=dict)   # id -> SpotOccupancy

    def update(self, spots, ox, oy, angles, ranges, range_min=0.3):
        changed = False
        for sid, v in scan_votes(spots, ox, oy, angles, ranges, self.cfg, range_min).items():
            if v == 0:
                continue
            st = self.spots.setdefault(sid, SpotOccupancy())
            before = st.state(self.cfg.decide)
            st.score = int(np.clip(st.score + v, -self.cfg.clamp, self.cfg.clamp))
            st.scans += 1
            changed |= st.state(self.cfg.decide) != before
        return changed

    def state(self, sid):
        st = self.spots.get(sid)
        return st.state(self.cfg.decide) if st else 'unknown'
