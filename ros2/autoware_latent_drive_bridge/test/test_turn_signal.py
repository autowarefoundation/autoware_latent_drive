import numpy as np

from autoware_latent_drive_bridge.lanelet_map import LaneletCenterlines
from autoware_latent_drive_bridge.route_points import RoutePointTracker
from autoware_latent_drive_bridge.turn_signal import RouteLanelet, TurnSignalPlanner


def planner():
    p = TurnSignalPlanner()
    p.set_route([RouteLanelet(0.0, 60.0), RouteLanelet(60.0, 80.0, "left"), RouteLanelet(80.0, 90.0, "left"),
                 RouteLanelet(90.0, 140.0, "straight"), RouteLanelet(140.0, 155.0, "right", turn_signal_distance_m=5.0),
                 RouteLanelet(155.0, 195.0)])
    return p


def test_on_from_the_search_distance_before_the_turn_until_its_end():
    p = planner()
    # stopped: 30 m before the left turn at 60 m; at 5 m/s: 3 s x 5 + 30 = 45 m before it
    assert p.direction(25.0, 0.0) is None
    assert p.direction(35.0, 0.0) == "left"
    assert p.direction(20.0, 5.0) == "left"
    assert p.direction(85.0, 5.0) == "left"  # consecutive left lanelets are one turn (60-90 m)
    assert p.direction(95.0, 0.0) is None


def test_a_lanelet_turn_signal_distance_overrides_the_search_distance():
    p = planner()
    assert p.direction(130.0, 5.0) is None  # the right turn starts at 140 m, its own distance is 5 m
    assert p.direction(137.0, 5.0) == "right"
    assert p.direction(156.0, 5.0) is None


def test_no_route_no_signal():
    assert TurnSignalPlanner().direction(10.0, 3.0) is None


def test_the_signal_goes_off_past_a_turn_at_the_end_of_the_route():
    # a 60 m approach then a 30.5 m left-turn lanelet, the route ending with the turn
    tracker = RoutePointTracker()
    tracker.set_route(np.array([[0.0, 0.0], [90.5, 0.0]]))
    p = TurnSignalPlanner()
    p.set_route([RouteLanelet(0.0, 60.0), RouteLanelet(60.0, 90.5, "left")])
    assert p.direction(tracker.progress_m(np.array([80.0, 0.0])), 3.0) == "left"
    for x in (90.6, 100.0, 120.0):  # past the route's end
        assert p.direction(tracker.progress_m(np.array([x, 0.0])), 3.0) is None, x


def test_turns_are_placed_on_the_route_the_ego_progress_is_measured_on():
    # two 50 m lanelets whose centerlines are 3.5 m apart sideways, then a 10 m left turn: the route polyline jumps
    # across the gap, so the turn starts about 53.5 m after the route's start, not at the lanelets' 100 m
    def lane(x0, x1, y):
        return np.array([[x0, y + 1.75], [x1, y + 1.75]]), np.array([[x0, y - 1.75], [x1, y - 1.75]])
    lanelets = LaneletCenterlines.from_bounds([
        (1, *lane(0.0, 50.0, 0.0), None, None),
        (2, *lane(50.0, 100.0, 3.5), None, None),
        (3, *lane(100.0, 110.0, 3.5), "left", None),
    ])
    tracker = RoutePointTracker()
    p = TurnSignalPlanner()
    p.set_route(lanelets.build_route([1, 2, 3], tracker))
    assert p.direction(tracker.progress_m(np.array([108.0, 3.5])), 3.0) == "left"  # 2 m before the turn ends
    assert p.direction(tracker.progress_m(np.array([111.0, 3.5])), 3.0) is None


def test_turns_on_a_route_that_crosses_itself():
    # straight, a left turn (10.3-30.15 m along the route), back west, then south across the first part
    parts = [np.array([[0.0, 0.0], [10.3, 0.0]]),
             np.array([[10.3, 0.0], [20.0, 0.0], [20.0, 10.15]]),
             np.array([[20.0, 10.15], [10.3, 10.15]]),
             np.array([[10.3, 10.15], [10.3, -10.0]])]
    tracker = RoutePointTracker()
    spans = tracker.set_route_parts(parts)
    assert np.allclose(spans[1], [10.3, 30.15], atol=1e-6)
    p = TurnSignalPlanner(intersection_search_distance_m=0.0)
    p.set_route([RouteLanelet(a, b, "left" if k == 1 else None) for k, (a, b) in enumerate(spans)])
    assert p.direction(tracker.progress_m(np.array([15.0, 0.0])), 0.0) == "left"  # inside the turn
