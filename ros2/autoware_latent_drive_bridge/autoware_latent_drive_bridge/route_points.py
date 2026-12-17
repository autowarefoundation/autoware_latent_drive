"""Route points for LatentDrive, computed the way autoware_latent_drive's StatusBuilder does.

Mirrors src/cpp/latentdrive/status_builder.cpp of autoware_latent_drive: the route polyline loses
its doubled-back vertices (RemoveReversals), is resampled every metre (ResamplePolyline), the ego
is projected on it near the previous projection (ProjectArclength with a hint, reset past 10 m),
and the points are taken that many metres of arc length ahead (PointAhead). The node then turns
these map-frame points into the ego frame itself (BuildWithRoutePoints).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

ROUTE_POINTS_M = (5.0, 10.0, 15.0, 20.0, 30.0, 50.0)
ROUTE_REVERSAL_DEG = 120.0
HINT_RESET_M = 10.0
PROJECTION_WINDOW = 80


def remove_reversals(points: np.ndarray, max_turn_rad: float) -> np.ndarray:
    """Drop repeated vertices, then vertices where the polyline turns by more than max_turn_rad."""
    out: list[np.ndarray] = []
    for p in np.asarray(points, np.float64):
        if not out or np.hypot(*(p - out[-1])) > 1e-3:
            out.append(p)
    if max_turn_rad <= 0.0:
        return np.array(out).reshape(-1, 2)
    removed = True
    while removed and len(out) > 2:
        removed = False
        for i in range(1, len(out) - 1):
            ax, ay = out[i] - out[i - 1]
            bx, by = out[i + 1] - out[i]
            turn = abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by))
            if turn > max_turn_rad:
                del out[i]
                removed = True
                break
    return np.array(out).reshape(-1, 2)


def resample_polyline(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Points every `step` metres of arc length, from the first vertex to the last."""
    points = np.asarray(points, np.float64)
    if len(points) == 0 or step <= 0.0:
        return np.zeros((0, 2))
    unique = [points[0]]
    for p in points[1:]:
        if np.hypot(*(p - unique[-1])) > 1e-3:
            unique.append(p)
    unique = np.array(unique)
    if len(unique) == 1:
        return unique
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(unique, axis=0).T))])
    out = []
    j = 0
    g = 0.0
    while g <= s[-1] + 1e-6:
        while j + 1 < len(unique) - 1 and s[j + 1] < g:
            j += 1
        span = s[j + 1] - s[j]
        u = min(max((g - s[j]) / span, 0.0), 1.0) if span > 0.0 else 0.0
        out.append(unique[j] + (unique[j + 1] - unique[j]) * u)
        g += step
    return np.array(out)


def project_arclength(route_1m: np.ndarray, position: np.ndarray, hint: Optional[int],
                      window: int = PROJECTION_WINDOW) -> int:
    """Index of the nearest 1 m vertex; with a hint, searched in [hint - 2, hint - 2 + window)."""
    n = len(route_1m)
    if n == 0:
        return 0
    lo = (hint - 2 if hint > 2 else 0) if hint is not None else 0
    hi = min(lo + window, n) if hint is not None else n
    if lo >= hi:
        return min(lo, n - 1)
    d = np.hypot(*(route_1m[lo:hi] - position).T)
    return lo + int(np.argmin(d))


def point_ahead(route_1m: np.ndarray, s_now: int, ahead_m: float) -> np.ndarray:
    """The point `ahead_m` metres past vertex s_now, clamped to the route's end."""
    last = len(route_1m) - 1
    s = min(float(s_now) + ahead_m, float(last))
    j = int(math.floor(s))
    f = s - j
    k = min(j + 1, last)
    return route_1m[j] + (route_1m[k] - route_1m[j]) * f


class RoutePointTracker:
    """Keeps the 1 m route and the projection hint across calls, as StatusBuilderImpl does."""

    def __init__(self, ahead_m: Sequence[float] = ROUTE_POINTS_M,
                 reversal_deg: float = ROUTE_REVERSAL_DEG) -> None:
        self.ahead_m = tuple(float(a) for a in ahead_m)
        self.reversal_rad = math.radians(reversal_deg)
        self.route_1m = np.zeros((0, 2))
        self.hint: Optional[int] = None

    def set_route(self, polyline: np.ndarray) -> None:
        self.route_1m = resample_polyline(remove_reversals(polyline, self.reversal_rad), 1.0)
        self.hint = None

    def project(self, ego_xy: np.ndarray) -> int:
        """The index of the 1 m vertex nearest the ego, searched near the last projection."""
        s_now = project_arclength(self.route_1m, ego_xy, self.hint)
        if self.hint is not None and np.hypot(*(self.route_1m[s_now] - ego_xy)) > HINT_RESET_M:
            s_now = project_arclength(self.route_1m, ego_xy, None)
        return s_now

    def progress_m(self, ego_xy: np.ndarray) -> float:
        """Metres along the route to the ego: its nearest vertex plus its offset along the route from there, so
        it keeps growing past the route's end (and goes below zero before its start). 0 without a route."""
        n = len(self.route_1m)
        if n < 2:
            return 0.0
        ego_xy = np.asarray(ego_xy, np.float64)
        s = self.project(ego_xy)
        a, b = (s, s + 1) if s + 1 < n else (s - 1, s)
        seg = self.route_1m[b] - self.route_1m[a]
        length = float(np.hypot(*seg))
        along = float(np.dot(ego_xy - self.route_1m[s], seg)) / length if length > 0.0 else 0.0
        return float(s) + along

    def locate_m(self, xy: np.ndarray, from_m: float = 0.0) -> float:
        """Metres along the route to the point nearest xy among those at or after from_m (never before from_m),
        with its offset along the route; 0 without a route."""
        n = len(self.route_1m)
        if n < 2:
            return 0.0
        xy = np.asarray(xy, np.float64)
        lo = min(max(int(math.floor(from_m)), 0), n - 1)
        s = lo + int(np.argmin(np.hypot(*(self.route_1m[lo:] - xy).T)))
        a, b = (s, s + 1) if s + 1 < n else (s - 1, s)
        seg = self.route_1m[b] - self.route_1m[a]
        length = float(np.hypot(*seg))
        along = float(np.dot(xy - self.route_1m[s], seg)) / length if length > 0.0 else 0.0
        return max(float(s) + along, from_m)

    def points(self, ego_xy: np.ndarray) -> Optional[np.ndarray]:
        """[K, 2] map-frame route points for the ego at ego_xy, or None without a route."""
        if len(self.route_1m) == 0:
            return None
        s_now = self.project(np.asarray(ego_xy, np.float64))
        self.hint = s_now
        return np.array([point_ahead(self.route_1m, s_now, a) for a in self.ahead_m])
