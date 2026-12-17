"""Lanelet centerlines and turn attributes from a lanelet2 OSM file, in Autoware's map frame.

The map is read the way Autoware's map loader reads it, by the map's projector (`/map/map_projector_info`):

* `Local`: the nodes' local_x / local_y tags are the map frame. This is read straight from the XML.
* `MGRS`, `LocalCartesianUTM`, `LocalCartesian`, `TransverseMercator`: Lanelet2 loads the file with the projector
  Autoware's geography_utils builds for that type (MGRS with the map's grid; the others about the map origin, the
  transverse Mercator one with the map's scale factor).

The centerline is the mean of the two bounds (turned to run the lanelet's way, the left bound on its left, as
Lanelet2 does) resampled to the same number of points by arc length, as Autoware's fine centerline does; with the
XML reader, a lanelet's own `centerline` way is used instead when the map has one.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

from .turn_signal import RouteLanelet

PROJECTED_TYPES = ("MGRS", "LocalCartesianUTM", "LocalCartesian", "TransverseMercator")
TM_DEFAULT_SCALE = 0.9996  # what the Python binding of TransverseMercatorProjector always uses


def _resample_by_ratio(line: np.ndarray, n: int) -> np.ndarray:
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0.0:
        return np.repeat(line[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], axis=1)


def _runs_opposite(left: np.ndarray, right: np.ndarray) -> bool:
    """Whether the right bound runs against the left one: its ends are nearer the left bound's opposite ends."""
    same = np.hypot(*(left[0] - right[0])) + np.hypot(*(left[-1] - right[-1]))
    crossed = np.hypot(*(left[0] - right[-1])) + np.hypot(*(left[-1] - right[0]))
    return bool(crossed < same)


def _align(left: np.ndarray, right: np.ndarray) -> tuple:
    """Both bounds running the lanelet's way, as Lanelet2's align() turns them: first the right bound along the
    left one, then both round if the left bound then lies on the right."""
    if _runs_opposite(left, right):
        right = right[::-1]
    direction = (left[-1] - left[0]) + (right[-1] - right[0])
    across = right.mean(axis=0) - left.mean(axis=0)  # from the left bound to the right one
    if direction[0] * across[1] - direction[1] * across[0] > 0.0:  # the "right" bound is on the left
        left, right = left[::-1], right[::-1]
    return left, right


def _centerline(left: np.ndarray, right: np.ndarray, resolution_m: float) -> np.ndarray:
    left, right = _align(left, right)  # a bound may be stored either way
    length = max(np.hypot(*np.diff(left, axis=0).T).sum(), np.hypot(*np.diff(right, axis=0).T).sum())
    n = max(int(math.ceil(length / resolution_m)) + 1, 2)
    return 0.5 * (_resample_by_ratio(left, n) + _resample_by_ratio(right, n))


def _signal_distance(value: Optional[str]) -> Optional[float]:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class LaneletCenterlines:
    """Centerlines (map frame, [N, 2]) and turn attributes of a map's lanelets, by lanelet id.

    LaneletCenterlines(osm_path) reads a `Local` map's XML; load_lanelet_map() picks the reader by projector."""

    def __init__(self, osm_path: Optional[str] = None, resolution_m: float = 1.0) -> None:
        self._lines: Dict[int, np.ndarray] = {}
        self._turn: Dict[int, Optional[str]] = {}
        self._signal: Dict[int, Optional[float]] = {}
        if osm_path is not None:
            self._read_local_xml(osm_path, resolution_m)

    def _read_local_xml(self, osm_path: str, resolution_m: float) -> None:
        root = ET.parse(osm_path).getroot()
        nodes: Dict[int, tuple] = {}
        for node in root.iter("node"):
            tags = {t.get("k"): t.get("v") for t in node.iter("tag")}
            if "local_x" not in tags or "local_y" not in tags:
                raise ValueError(f"{osm_path}: node {node.get('id')} has no local_x/local_y, which a map with "
                                 "projector_type Local needs")
            nodes[int(node.get("id"))] = (float(tags["local_x"]), float(tags["local_y"]))
        ways: Dict[int, np.ndarray] = {}
        for way in root.iter("way"):
            refs = [int(nd.get("ref")) for nd in way.iter("nd")]
            ways[int(way.get("id"))] = np.array([nodes[r] for r in refs], np.float64)
        for rel in root.iter("relation"):
            tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
            if tags.get("type") != "lanelet":
                continue
            lanelet_id = int(rel.get("id"))
            members = {m.get("role"): int(m.get("ref")) for m in rel.iter("member") if m.get("type") == "way"}
            if "centerline" in members and members["centerline"] in ways:
                line = ways[members["centerline"]]
            elif "left" in members and "right" in members:
                line = _centerline(ways[members["left"]], ways[members["right"]], resolution_m)
            else:
                continue
            self._add(lanelet_id, line, tags.get("turn_direction"), _signal_distance(tags.get("turn_signal_distance")))

    def _add(self, lanelet_id: int, line: np.ndarray, turn: Optional[str], signal: Optional[float]) -> None:
        self._lines[lanelet_id] = line
        self._turn[lanelet_id] = turn
        self._signal[lanelet_id] = signal

    @classmethod
    def from_bounds(cls, lanelets: Iterable[tuple], resolution_m: float = 1.0) -> "LaneletCenterlines":
        """From (id, left [N, 2], right [M, 2], turn_direction or None, turn_signal_distance or None) tuples."""
        out = cls()
        for lanelet_id, left, right, turn, signal in lanelets:
            out._add(int(lanelet_id), _centerline(np.asarray(left, np.float64), np.asarray(right, np.float64),
                                                  resolution_m), turn, signal)
        return out

    def __contains__(self, lanelet_id: int) -> bool:
        return lanelet_id in self._lines

    def __len__(self) -> int:
        return len(self._lines)

    def centerline(self, lanelet_id: int) -> np.ndarray:
        return self._lines[lanelet_id]

    def turn_direction(self, lanelet_id: int) -> Optional[str]:
        return self._turn.get(lanelet_id)

    def route_polyline(self, lanelet_ids: Iterable[int]) -> np.ndarray:
        """The centerlines of the route's preferred lanelets, end to end."""
        parts = [self._lines[i] for i in lanelet_ids if i in self._lines]
        if not parts:
            return np.zeros((0, 2))
        return np.concatenate(parts, axis=0)

    def route_lanelets(self, lanelet_ids: Sequence[int], tracker) -> list:
        """RouteLanelet of the route's lanelets found in the map, in route order, placed on tracker's route (the one
        the ego's progress is measured on): each starts and ends where its centerline's ends fall on that route."""
        out = []
        from_m = 0.0
        for i in lanelet_ids:
            if i not in self._lines:
                continue
            line = self._lines[i]
            start = tracker.locate_m(line[0], from_m)
            end = tracker.locate_m(line[-1], start)
            out.append(RouteLanelet(start, end, self._turn.get(i), self._signal.get(i)))
            from_m = start
        return out


def lanelet2_projector(projector_type: str, mgrs_grid: str = "", origin: tuple = (0.0, 0.0, 0.0)):
    """The Lanelet2 projector Autoware's geography_utils uses for a projected map (needs lanelet2 and
    autoware_lanelet2_extension_python)."""
    import lanelet2.io
    import lanelet2.projection
    from autoware_lanelet2_extension_python import projection as autoware_projection

    gps_origin = lanelet2.io.Origin(*origin)
    if projector_type == "MGRS":
        projector = autoware_projection.MGRSProjector()
        projector.setMGRSCode(mgrs_grid)
        return projector
    if projector_type == "LocalCartesianUTM":
        return lanelet2.projection.UtmProjector(gps_origin)
    if projector_type == "TransverseMercator":
        return autoware_projection.TransverseMercatorProjector(gps_origin)  # scale 0.9996; see load_lanelet_map
    if projector_type == "LocalCartesian":
        return lanelet2.projection.LocalCartesianProjector(gps_origin)
    raise ValueError(f"unsupported map projector type {projector_type!r}; supported: Local, {', '.join(PROJECTED_TYPES)}")


def load_lanelet_map(osm_path: str, projector_type: str, mgrs_grid: str = "", origin: tuple = (0.0, 0.0, 0.0),
                     scale_factor: float = TM_DEFAULT_SCALE, resolution_m: float = 1.0) -> LaneletCenterlines:
    """The map's lanelets in Autoware's map frame, read as Autoware's map loader reads a map of that projector.

    Autoware projects a TransverseMercator map with the map's scale_factor; the Python binding takes none and uses
    0.9996. Transverse Mercator coordinates about the origin are proportional to the scale factor, so they are
    rescaled by scale_factor / 0.9996 (a factor that is not positive is taken as 0.9996)."""
    if projector_type == "Local":
        return LaneletCenterlines(osm_path, resolution_m)
    import lanelet2.io

    projector = lanelet2_projector(projector_type, mgrs_grid, origin)
    lanelet_map = lanelet2.io.load(osm_path, projector)
    scale = 1.0
    if projector_type == "TransverseMercator" and scale_factor > 0.0:
        scale = scale_factor / TM_DEFAULT_SCALE
    items = []
    for lanelet in lanelet_map.laneletLayer:
        attributes = dict(lanelet.attributes)
        left = [(p.x * scale, p.y * scale) for p in lanelet.leftBound]
        right = [(p.x * scale, p.y * scale) for p in lanelet.rightBound]
        if len(left) < 2 or len(right) < 2:
            continue
        items.append((lanelet.id, left, right, attributes.get("turn_direction"),
                      _signal_distance(attributes.get("turn_signal_distance"))))
    return LaneletCenterlines.from_bounds(items, resolution_m)
