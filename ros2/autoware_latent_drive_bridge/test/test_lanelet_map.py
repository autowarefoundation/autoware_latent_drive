import numpy as np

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
    <tag k="type" v="lanelet"/></relation>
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
