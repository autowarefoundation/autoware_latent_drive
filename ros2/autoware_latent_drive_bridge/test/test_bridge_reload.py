import types

import numpy as np
import pytest


def test_a_route_is_built_again_when_the_map_is_read_again(monkeypatch):
    pytest.importorskip("rclpy")
    pytest.importorskip("autoware_map_msgs")
    from autoware_latent_drive_bridge import bridge_node
    from autoware_latent_drive_bridge.lanelet_map import LaneletCenterlines
    from autoware_latent_drive_bridge.route_points import RoutePointTracker
    from autoware_latent_drive_bridge.turn_signal import TurnSignalPlanner

    def fake_load(path, projector_type, mgrs_grid, origin, scale_factor):
        x0 = 1000.0 * origin[0]  # a map that lies elsewhere for another origin
        return LaneletCenterlines.from_bounds([(1, [[x0, 1.75], [x0 + 50, 1.75]], [[x0, -1.75], [x0 + 50, -1.75]],
                                               None, None)])
    monkeypatch.setattr(bridge_node, "load_lanelet_map", fake_load)
    log = types.SimpleNamespace(info=lambda *a, **k: None, error=lambda *a, **k: None, warn=lambda *a, **k: None)
    node = types.SimpleNamespace(lanelet2_map="map.osm", lanelets=None, projector=None, route_msg=None,
                                 tracker=RoutePointTracker(), turns=TurnSignalPlanner(), get_logger=lambda: log)
    node.on_route = lambda msg: bridge_node.LatentDriveBridge.on_route(node, msg)

    def projector(lat):
        return types.SimpleNamespace(projector_type="TransverseMercator", mgrs_grid="", scale_factor=0.9996,
                                     map_origin=types.SimpleNamespace(latitude=lat, longitude=0.0, altitude=0.0))
    route = types.SimpleNamespace(segments=[types.SimpleNamespace(preferred_primitive=types.SimpleNamespace(id=1))])

    node.on_route(route)  # before the map: waits
    assert len(node.tracker.route_1m) == 0
    bridge_node.LatentDriveBridge.on_projector(node, projector(0.0))
    assert np.allclose(node.tracker.route_1m[0], [0.0, 0.0])
    bridge_node.LatentDriveBridge.on_projector(node, projector(1.0))  # the map read again elsewhere
    assert np.allclose(node.tracker.route_1m[0], [1000.0, 0.0])
