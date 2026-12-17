import numpy as np
import pytest

from autoware_latent_drive_bridge.lanelet_map import LaneletCenterlines

OSM = """<?xml version="1.0"?>
<osm version="0.6">
  <node id="1" lat="0" lon="0"><tag k="local_x" v="0"/><tag k="local_y" v="1"/></node>
  <node id="2" lat="0" lon="0"><tag k="local_x" v="10"/><tag k="local_y" v="1"/></node>
  <node id="3" lat="0" lon="0"><tag k="local_x" v="0"/><tag k="local_y" v="-1"/></node>
  <node id="4" lat="0" lon="0"><tag k="local_x" v="10"/><tag k="local_y" v="-1"/></node>
  <way id="10"><nd ref="1"/><nd ref="2"/></way>
  <way id="11"><nd ref="3"/><nd ref="4"/></way>
  <way id="12"><nd ref="4"/><nd ref="3"/></way>
  <way id="13"><nd ref="2"/><nd ref="1"/></way>
  <relation id="100"><member type="way" ref="10" role="left"/><member type="way" ref="11" role="right"/>
    <tag k="type" v="lanelet"/><tag k="turn_direction" v="left"/><tag k="turn_signal_distance" v="12.5"/></relation>
  <relation id="101"><member type="way" ref="10" role="left"/><member type="way" ref="12" role="right"/>
    <tag k="type" v="lanelet"/></relation>
  <relation id="102"><member type="way" ref="13" role="left"/><member type="way" ref="11" role="right"/>
    <tag k="type" v="lanelet"/></relation>
  <relation id="103"><member type="way" ref="13" role="left"/><member type="way" ref="12" role="right"/>
    <tag k="type" v="lanelet"/></relation>
</osm>
"""


def test_centerline_of_aligned_bounds(tmp_path):
    path = tmp_path / "map.osm"
    path.write_text(OSM)
    line = LaneletCenterlines(str(path)).centerline(100)
    assert np.allclose(line[0], [0.0, 0.0]) and np.allclose(line[-1], [10.0, 0.0])


def test_centerline_when_the_right_bound_runs_the_other_way(tmp_path):
    # Lanelet2 maps may store a bound in either direction; the loader inverts it to match
    path = tmp_path / "map.osm"
    path.write_text(OSM)
    line = LaneletCenterlines(str(path)).centerline(101)
    assert np.allclose(line[0], [0.0, 0.0]) and np.allclose(line[-1], [10.0, 0.0])
    assert np.allclose(line[:, 1], 0.0)


def test_centerline_when_the_left_bound_or_both_run_the_other_way(tmp_path):
    # the lanelet runs so that its left bound is on its left, whichever way the ways are stored
    path = tmp_path / "map.osm"
    path.write_text(OSM)
    lanelets = LaneletCenterlines(str(path))
    for lanelet_id in (102, 103):
        line = lanelets.centerline(lanelet_id)
        assert np.allclose(line[0], [0.0, 0.0]) and np.allclose(line[-1], [10.0, 0.0]), lanelet_id


def test_turn_attributes_and_route_lanelets(tmp_path):
    path = tmp_path / "map.osm"
    path.write_text(OSM)
    lanelets = LaneletCenterlines(str(path))
    assert lanelets.turn_direction(100) == "left" and lanelets.turn_direction(101) is None
    from autoware_latent_drive_bridge.route_points import RoutePointTracker
    tracker = RoutePointTracker()
    route = lanelets.build_route([100, 999], tracker)  # 999 is not in the map
    assert len(route) == 1
    assert abs(route[0].start_m) < 1e-9 and abs(route[0].end_m - 10.0) < 1e-9
    assert route[0].turn_direction == "left" and route[0].turn_signal_distance_m == 12.5


# a 10 m eastward lanelet 3.5 m wide near 35.0 N 139.0 E, in latitude / longitude only (no local_x / local_y)
LATLON_OSM = """<?xml version="1.0"?>
<osm version="0.6">
  <node id="1" lat="35.0000158" lon="139.0000000"/>
  <node id="2" lat="35.0000158" lon="139.0001098"/>
  <node id="3" lat="34.9999842" lon="139.0000000"/>
  <node id="4" lat="34.9999842" lon="139.0001098"/>
  <way id="10"><nd ref="1"/><nd ref="2"/></way>
  <way id="11"><nd ref="3"/><nd ref="4"/></way>
  <relation id="100"><member type="way" ref="10" role="left"/><member type="way" ref="11" role="right"/>
    <tag k="type" v="lanelet"/><tag k="subtype" v="road"/><tag k="turn_direction" v="right"/></relation>
</osm>
"""


def test_a_projected_map_is_read_with_lanelet2(tmp_path):
    pytest.importorskip("lanelet2")
    pytest.importorskip("autoware_lanelet2_extension_python")
    from autoware_latent_drive_bridge.lanelet_map import load_lanelet_map
    path = tmp_path / "map.osm"
    path.write_text(LATLON_OSM)
    for projector_type in ("LocalCartesianUTM", "TransverseMercator"):
        lanelets = load_lanelet_map(str(path), projector_type, origin=(35.0, 139.0, 0.0))
        line = lanelets.centerline(100)
        assert np.allclose(line[0], [0.0, 0.0], atol=0.2), projector_type  # about the origin
        step = line[-1] - line[0]
        assert abs(np.hypot(*step) - 10.0) < 0.1, projector_type
        # eastward, give or take the grid convergence (about 1.1 deg for UTM zone 54 at 139 E)
        assert abs(np.degrees(np.arctan2(step[1], step[0]))) < 2.0, projector_type
        assert lanelets.turn_direction(100) == "right"
    mgrs = load_lanelet_map(str(path), "MGRS", mgrs_grid="54SUD").centerline(100)
    assert abs(np.hypot(*(mgrs[-1] - mgrs[0])) - 10.0) < 0.2


def test_an_unknown_projector_is_refused(tmp_path):
    pytest.importorskip("lanelet2")
    pytest.importorskip("autoware_lanelet2_extension_python")
    from autoware_latent_drive_bridge.lanelet_map import load_lanelet_map
    path = tmp_path / "map.osm"
    path.write_text(LATLON_OSM)
    with pytest.raises(ValueError):
        load_lanelet_map(str(path), "NoSuchProjector")


def test_local_cartesian_and_the_transverse_mercator_scale_factor(tmp_path):
    pytest.importorskip("lanelet2")
    pytest.importorskip("autoware_lanelet2_extension_python")
    from autoware_latent_drive_bridge.lanelet_map import load_lanelet_map
    path = tmp_path / "map.osm"
    path.write_text(LATLON_OSM)
    line = load_lanelet_map(str(path), "LocalCartesian", origin=(35.0, 139.0, 0.0)).centerline(100)
    assert np.allclose(line[0], [0.0, 0.0], atol=0.2) and abs(np.hypot(*(line[-1] - line[0])) - 10.0) < 0.1
    # coordinates scale with the factor: 1.0 against the default 0.9996
    default = load_lanelet_map(str(path), "TransverseMercator", origin=(35.0, 139.0, 0.0)).centerline(100)
    unit = load_lanelet_map(str(path), "TransverseMercator", origin=(35.0, 139.0, 0.0),
                            scale_factor=1.0).centerline(100)
    assert np.allclose(unit, default * (1.0 / 0.9996), atol=1e-6)


# the same lanelet with a custom centerline 1 m left of the middle
CUSTOM_CENTERLINE_OSM = LATLON_OSM.replace(
    '  <way id="10">',
    '  <node id="5" lat="35.0000090" lon="139.0000000"/>\n  <node id="6" lat="35.0000090" lon="139.0001098"/>\n'
    '  <way id="12"><nd ref="5"/><nd ref="6"/></way>\n  <way id="10">').replace(
    '<member type="way" ref="11" role="right"/>',
    '<member type="way" ref="11" role="right"/><member type="way" ref="12" role="centerline"/>')


def test_a_projected_map_keeps_a_custom_centerline(tmp_path):
    pytest.importorskip("lanelet2")
    pytest.importorskip("autoware_lanelet2_extension_python")
    from autoware_latent_drive_bridge.lanelet_map import load_lanelet_map
    path = tmp_path / "map.osm"
    path.write_text(CUSTOM_CENTERLINE_OSM)
    line = load_lanelet_map(str(path), "TransverseMercator", origin=(35.0, 139.0, 0.0)).centerline(100)
    assert abs(line[0][1] - 1.0) < 0.1  # the custom centerline, not the middle of the bounds (y = 0)
