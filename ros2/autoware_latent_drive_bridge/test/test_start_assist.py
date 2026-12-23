import numpy as np

from autoware_latent_drive_bridge.route_points import RoutePointTracker


def test_start_assist_on_a_curve_follows_its_headings():
    from autoware_latent_drive_bridge.plan import follow_route
    r = 20.0
    ang = np.linspace(0.0, 1.5, 200)
    tr = RoutePointTracker()
    tr.set_route(np.stack([r * np.sin(ang), r * (1 - np.cos(ang))], axis=1))
    traj = follow_route(tr.route_1m, 0, np.array([0.0, 0.0]), 3.0, speed_mps=2.0, length_m=30.0)
    assert np.allclose(traj.v, 2.0) and np.allclose(traj.z, 3.0)
    assert np.allclose(np.diff(np.unwrap(traj.yaw))[2:-2], 1.0 / r, atol=0.01)  # headings follow the curve
    assert np.all(traj.yaw_rate == 0.0)  # the heading rates stay zero (see follow_route)
    assert np.all(np.diff(traj.t) > 0.0)


def test_duration_parts_stay_in_range():
    from autoware_latent_drive_bridge.plan import duration_parts
    assert duration_parts(0.9999999999999999) == (1, 0)
    assert duration_parts(1.25) == (1, 250_000_000)
    assert duration_parts(0.0) == (0, 0)
