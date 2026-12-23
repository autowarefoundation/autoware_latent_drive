"""Turn signals from the route's lanelets, the way behavior_path_planner's TurnSignalDecider signals at
intersections.

A run of route lanelets with the same `turn_direction` (left or right) is one turn. The signal is on from
`search_time_s` x speed + `intersection_search_distance_m` before the turn's first lanelet (or that lanelet's
`turn_signal_distance` attribute, when it has one) until the end of its last lanelet. The defaults are
behavior_path_planner's (turn_signal_search_time 3.0 s, turn_signal_intersection_search_distance 30.0 m).
Positions are metres along the route the ego's progress is measured on (RoutePointTracker's), so the lanelets
are placed on that route (LaneletCenterlines.route_lanelets).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

SEARCH_TIME_S = 3.0
INTERSECTION_SEARCH_DISTANCE_M = 30.0


@dataclass(frozen=True)
class RouteLanelet:
    start_m: float                             # where the lanelet starts and ends along the route
    end_m: float
    turn_direction: Optional[str] = None       # left, right, straight or None
    turn_signal_distance_m: Optional[float] = None


class TurnSignalPlanner:
    def __init__(self, search_time_s: float = SEARCH_TIME_S,
                 intersection_search_distance_m: float = INTERSECTION_SEARCH_DISTANCE_M) -> None:
        self.search_time_s = search_time_s
        self.intersection_search_distance_m = intersection_search_distance_m
        self.turns: list = []  # (start_m, end_m, direction, signal distance or None) along the route

    def set_route(self, lanelets: Sequence[RouteLanelet]) -> None:
        """The route's lanelets in route order; consecutive ones with the same turn direction are one turn."""
        self.turns = []
        previous = None
        for ll in lanelets:
            if ll.turn_direction in ("left", "right"):
                if previous is not None and previous.turn_direction == ll.turn_direction and self.turns:
                    start, _, direction, distance = self.turns[-1]
                    self.turns[-1] = (start, max(ll.end_m, start), direction, distance)
                else:
                    self.turns.append((ll.start_m, ll.end_m, ll.turn_direction, ll.turn_signal_distance_m))
            previous = ll

    def direction(self, s_m: float, speed_mps: float) -> Optional[str]:
        """left, right or None for the ego s_m metres along the route at speed_mps."""
        base = self.search_time_s * max(speed_mps, 0.0) + self.intersection_search_distance_m
        for start, end, direction, distance in self.turns:
            search = distance if distance is not None else base
            if start - search < s_m < end:
                return direction
        return None
