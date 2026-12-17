from autoware_latent_drive_bridge.pose_history import PoseHistory


def test_nearest_pose_within_the_gap():
    h = PoseHistory()
    for k in range(10):
        h.add(10.0 + 0.02 * k, float(k), 0.0, 0.0)
    assert h.at(10.05, 0.1)[1] in (2.0, 3.0)
    assert h.at(11.0, 0.1) is None


def test_a_clock_that_goes_back_drops_the_earlier_run():
    h = PoseHistory()
    h.add(10.0, 100.0, 0.0, 0.0)
    h.add(12.0, 110.0, 0.0, 0.0)
    assert h.add(10.0, 0.0, 0.0, 0.0)  # a new run restarts the simulated clock
    assert len(h) == 1
    assert h.at(10.0, 0.1)[1] == 0.0


def test_the_pose_keeps_its_elevation():
    h = PoseHistory()
    h.add(10.0, 1.0, 2.0, 0.5, 25.0)
    assert h.at(10.0, 0.1)[4] == 25.0
