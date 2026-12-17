import math

import numpy as np

from autoware_latent_drive_bridge.plan import plan_to_map
from autoware_latent_drive_bridge.route_points import (RoutePointTracker, point_ahead, project_arclength,
                                               remove_reversals, resample_polyline)


def test_resample_straight_line_every_metre():
    out = resample_polyline(np.array([[0.0, 0.0], [10.0, 0.0]]), 1.0)
    assert out.shape == (11, 2)
    assert np.allclose(out[:, 0], np.arange(11))


def test_remove_reversals_drops_a_doubling_back_vertex():
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [9.0, 0.0], [20.0, 0.0]])
    out = remove_reversals(pts, math.radians(120.0))
    assert np.all(np.diff(out[:, 0]) > 0)


def test_point_ahead_clamps_to_the_end():
    route = resample_polyline(np.array([[0.0, 0.0], [20.0, 0.0]]), 1.0)
    assert np.allclose(point_ahead(route, 3, 5.0), [8.0, 0.0])
    assert np.allclose(point_ahead(route, 3, 50.0), [20.0, 0.0])


def test_projection_with_hint_searches_a_window():
    route = resample_polyline(np.array([[0.0, 0.0], [200.0, 0.0]]), 1.0)
    assert project_arclength(route, np.array([150.0, 1.0]), None) == 150
    # With the hint at 0 the window [0, 80) cannot reach 150
    assert project_arclength(route, np.array([150.0, 1.0]), 0) == 79


def test_tracker_gives_six_points_ahead_and_resets_far_from_the_hint():
    tr = RoutePointTracker()
    tr.set_route(np.array([[0.0, 0.0], [300.0, 0.0]]))
    pts = tr.points(np.array([10.0, 0.5]))
    assert pts.shape == (6, 2)
    assert np.allclose(pts[:, 0], [15, 20, 25, 30, 40, 60])
    pts = tr.points(np.array([200.0, 0.0]))  # a jump past the window: projected afresh
    assert np.allclose(pts[0], [205.0, 0.0])


def test_plan_to_map_rotates_and_differentiates():
    plan = np.array([[1.0 * (k + 1), 0.0, 0.0] for k in range(40)])  # 10 m/s straight ahead
    tr = plan_to_map(plan, 5.0, 2.0, math.pi / 2)
    assert len(tr.t) == 41
    assert np.allclose(tr.x[[0, -1]], [5.0, 5.0], atol=1e-9)
    assert np.allclose(tr.y[[0, -1]], [2.0, 42.0])
    assert np.allclose(tr.v, 10.0)
    assert np.allclose(tr.a, 0.0)


def test_plan_to_map_keeps_the_ego_elevation():
    plan = np.array([[1.0 * (k + 1), 0.0, 0.0] for k in range(40)])
    tr = plan_to_map(plan, 5.0, 2.0, 0.0, ego_z=25.0)
    assert np.allclose(tr.z, 25.0)
