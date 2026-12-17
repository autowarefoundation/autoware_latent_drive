from autoware_latent_drive_bridge.turn_signal import RouteLanelet, TurnSignalPlanner


def planner():
    p = TurnSignalPlanner()
    p.set_route([RouteLanelet(60.0), RouteLanelet(20.0, "left"), RouteLanelet(10.0, "left"),
                 RouteLanelet(50.0, "straight"), RouteLanelet(15.0, "right", turn_signal_distance_m=5.0),
                 RouteLanelet(40.0)])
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
