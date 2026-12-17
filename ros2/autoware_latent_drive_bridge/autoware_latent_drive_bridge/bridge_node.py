"""Glue between Autoware and autoware_latent_drive's latentdrive_node.

latentdrive_node was written to replay recorded drives: it reads JPEG frames, the localization
and the route points the vehicle's planner published, and publishes its plan in base_link. This
node supplies those inputs from a running Autoware and hands the plan back:

* camera: CARLA publishes raw frames; each is JPEG-encoded onto the topic the planner reads.
* route points: from /planning/mission_planning/route and the lanelet2 map, computed as the
  planner's StatusBuilder does (route_points.py), stamped with the camera frame and published
  just before it, so the plan of that frame never waits for them.
* plan: ~/plan (base_link, stamped with its frame) becomes map-frame CandidateTrajectories for
  Autoware's trajectory_modifier, the same hand-off as the diffusion planner's.
* start assist (off unless start_assist_speed_mps > 0): Autoware engages a stopped ego (localization is
  initialized at a standstill), and from a standstill the one-camera models plan to stay where they are.
  While the ego is slower than start_assist_until_mps, the candidate follows the route centerline at
  start_assist_speed_mps instead; past that speed every candidate is LatentDrive's own plan.
* map: read as Autoware's map loader reads it, by the projector on /map/map_projector_info (Local, MGRS,
  LocalCartesianUTM, LocalCartesian, TransverseMercator; lanelet_map.py). The route waits for the map.
* turn signals: on /planning/turn_indicators_cmd and in the candidate, from the route lanelets' turn_direction,
  as behavior_path_planner signals at intersections (turn_signal.py).
* goal: not handled here. The route runs to the end of its last lanelet, and nothing in this pipeline stops the
  ego at the goal pose (see the README's limitations).
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Optional

import cv2
import numpy as np
import rclpy
from autoware_internal_planning_msgs.msg import CandidateTrajectories, CandidateTrajectory, GeneratorInfo
from autoware_map_msgs.msg import MapProjectorInfo
from autoware_planning_msgs.msg import LaneletRoute, TrajectoryPoint
from autoware_vehicle_msgs.msg import TurnIndicatorsCommand
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from unique_identifier_msgs.msg import UUID

from .lanelet_map import LaneletCenterlines, load_lanelet_map
from .plan import PLAN_DT_S, duration_parts, follow_route, plan_to_map
from .pose_history import PoseHistory
from .route_points import RoutePointTracker
from .turn_signal import TurnSignalPlanner

GENERATOR_UUID = uuid.uuid5(uuid.NAMESPACE_URL, "autoware_latent_drive_bridge/latentdrive").bytes
TRANSIENT = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)


def _stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class LatentDriveBridge(Node):
    def __init__(self) -> None:
        super().__init__("latentdrive_bridge")
        p = self.declare_parameter
        self.image_in = p("image_in", "/sensing/camera/camera0/image").value
        self.image_out = p("image_out", "/sensing/camera/camera0/image_raw/compressed").value
        self.jpeg_quality = int(p("jpeg_quality", 95).value)
        self.lanelet2_map = p("lanelet2_map_path", "").value
        route_points_topic = p("route_points_topic", "/tensorrt_e2e/debug/latentdrive/route_points").value
        plan_topic = p("plan_topic", "latentdrive_node/plan").value
        output_topic = p("output_trajectories", "/planning/generator/latentdrive/candidate_trajectories").value
        turn_topic = p("output_turn_indicators", "/planning/turn_indicators_cmd").value
        self.max_pose_gap_s = float(p("max_pose_gap_s", 0.1).value)
        self.assist_speed = float(p("start_assist_speed_mps", 0.0).value)
        self.assist_until = float(p("start_assist_until_mps", 1.5).value)
        self.assist_length_m = float(p("start_assist_length_m", 30.0).value)
        self.speed = 0.0

        if not self.lanelet2_map:
            raise RuntimeError("lanelet2_map_path is required (the map_path's lanelet2_map.osm)")
        self.lanelets: Optional[LaneletCenterlines] = None  # loaded once the map's projector is known
        self.projector: Optional[tuple] = None
        self.route_msg: Optional[LaneletRoute] = None  # the latest route, built again whenever the map is read
        self.tracker = RoutePointTracker()
        self.turns = TurnSignalPlanner()
        self.poses = PoseHistory()

        self.pub_route_points = self.create_publisher(PoseArray, route_points_topic, 10)
        self.pub_image = self.create_publisher(CompressedImage, self.image_out, qos_profile_sensor_data)
        self.pub_traj = self.create_publisher(CandidateTrajectories, output_topic, 1)
        self.pub_turn = self.create_publisher(TurnIndicatorsCommand, turn_topic, 1)
        self.create_subscription(Image, self.image_in, self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_odom, 10)
        self.create_subscription(MapProjectorInfo, "/map/map_projector_info", self.on_projector, TRANSIENT)
        self.create_subscription(LaneletRoute, "/planning/mission_planning/route", self.on_route, TRANSIENT)
        self.create_subscription(Path, plan_topic, self.on_plan, 1)
        self.create_timer(0.1, self.on_turn_timer)
        self.create_timer(10.0, self.on_report)

        self.n_frames = 0
        self.n_plans = 0
        self.n_assist = 0
        self.plan_lag_s: list = []
        self.encode_ms: list = []

    # --- inputs --------------------------------------------------------------------------------
    def on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self.speed = float(msg.twist.twist.linear.x)
        pos = msg.pose.pose.position
        if self.poses.add(_stamp_s(msg.header.stamp), pos.x, pos.y, _yaw(q), pos.z):
            self.get_logger().info("the clock went back: earlier poses dropped")

    def on_projector(self, msg: MapProjectorInfo) -> None:
        origin = (msg.map_origin.latitude, msg.map_origin.longitude, msg.map_origin.altitude)
        projector = (msg.projector_type, msg.mgrs_grid, origin, float(msg.scale_factor))
        if projector == self.projector:
            return
        t0 = time.monotonic()
        try:
            self.lanelets = load_lanelet_map(self.lanelet2_map, msg.projector_type, msg.mgrs_grid, origin,
                                             float(msg.scale_factor))
        except (ValueError, ImportError, RuntimeError) as e:
            self.get_logger().error(f"cannot read {self.lanelet2_map} with projector {msg.projector_type}: {e}")
            return
        self.projector = projector
        self.get_logger().info(f"{len(self.lanelets)} lanelets from {self.lanelet2_map} ({msg.projector_type}) "
                               f"in {time.monotonic() - t0:.2f} s")
        if self.route_msg is not None:  # a route that waited, or the current one on a map read again
            self.on_route(self.route_msg)

    def on_route(self, msg: LaneletRoute) -> None:
        self.route_msg = msg
        if self.lanelets is None:
            self.get_logger().info("route received; it waits for the map (/map/map_projector_info)")
            return
        ids = [seg.preferred_primitive.id for seg in msg.segments]
        missing = [i for i in ids if i not in self.lanelets]
        polyline = self.lanelets.route_polyline(ids)
        self.tracker.set_route(polyline)
        self.turns.set_route(self.lanelets.route_lanelets(ids, self.tracker))
        self.get_logger().info(f"route: {len(ids)} lanelets {ids}, {len(self.tracker.route_1m)} m"
                               + (f"; not in the map: {missing}" if missing else ""))

    def pose_at(self, stamp_s: float) -> Optional[tuple]:
        return self.poses.at(stamp_s, self.max_pose_gap_s)

    def on_image(self, msg: Image) -> None:
        self.n_frames += 1
        stamp_s = _stamp_s(msg.header.stamp)
        pose = self.pose_at(stamp_s) or self.poses.latest()
        if pose is not None:
            pts = self.tracker.points(np.array(pose[1:3]))
            if pts is not None:
                arr = PoseArray()
                arr.header.stamp = msg.header.stamp
                arr.header.frame_id = "map"
                for x, y in pts:
                    ps = Pose()
                    ps.position.x, ps.position.y = float(x), float(y)
                    ps.orientation.w = 1.0
                    arr.poses.append(ps)
                self.pub_route_points.publish(arr)

        t0 = time.perf_counter()
        channels = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3}.get(msg.encoding)
        if channels is None:
            self.get_logger().error(f"unsupported image encoding {msg.encoding}", throttle_duration_sec=5.0)
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * channels]
        img = img.reshape(msg.height, msg.width, channels)
        conv = {"bgra8": cv2.COLOR_BGRA2BGR, "rgba8": cv2.COLOR_RGBA2BGR, "rgb8": cv2.COLOR_RGB2BGR}.get(msg.encoding)
        bgr = cv2.cvtColor(img, conv) if conv is not None else img
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = "jpeg"
        out.data = jpg.tobytes()
        self.pub_image.publish(out)
        self.encode_ms.append((time.perf_counter() - t0) * 1e3)

    # --- output --------------------------------------------------------------------------------
    def on_plan(self, msg: Path) -> None:
        stamp_s = _stamp_s(msg.header.stamp)
        pose = self.pose_at(stamp_s)
        if pose is None or not msg.poses:
            self.get_logger().warn("plan without an ego pose at its stamp; dropped", throttle_duration_sec=5.0)
            return
        assist = self.assist_speed > 0.0 and self.speed < self.assist_until
        traj = self.route_start(pose) if assist else None
        if traj is None:
            assist = False
            plan = np.array([[ps.pose.position.x, ps.pose.position.y, _yaw(ps.pose.orientation)] for ps in msg.poses])
            traj = plan_to_map(plan, pose[1], pose[2], pose[3], PLAN_DT_S, pose[4])

        cand = CandidateTrajectory()
        cand.header.stamp = msg.header.stamp
        cand.header.frame_id = "map"
        cand.generator_id = UUID(uuid=list(GENERATOR_UUID))
        for i in range(len(traj.t)):
            pt = TrajectoryPoint()
            sec, nanosec = duration_parts(float(traj.t[i]))
            pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
            pt.pose.position.x = float(traj.x[i])
            pt.pose.position.y = float(traj.y[i])
            pt.pose.position.z = float(traj.z[i])
            pt.pose.orientation.z = math.sin(traj.yaw[i] / 2.0)
            pt.pose.orientation.w = math.cos(traj.yaw[i] / 2.0)
            pt.longitudinal_velocity_mps = float(traj.v[i])
            pt.acceleration_mps2 = float(traj.a[i])
            pt.heading_rate_rps = float(traj.yaw_rate[i])
            cand.points.append(pt)
        cand.turn_indicators_command.stamp = msg.header.stamp
        cand.turn_indicators_command.command = self.turn_command()
        info = GeneratorInfo()
        info.generator_id = UUID(uuid=list(GENERATOR_UUID))
        info.generator_name = String(data="latentdrive")
        out = CandidateTrajectories()
        out.candidate_trajectories.append(cand)
        out.generator_info.append(info)
        self.pub_traj.publish(out)
        self.n_plans += 1
        self.n_assist += int(assist)
        self.plan_lag_s.append(self.get_clock().now().nanoseconds * 1e-9 - stamp_s)

    def route_start(self, pose: tuple):
        """The route centerline ahead of the ego at the assist speed, as a MapTrajectory; None without a route."""
        route = self.tracker.route_1m
        if len(route) < 3:
            return None
        ego = np.array(pose[1:3])
        return follow_route(route, self.tracker.project(ego), ego, pose[4], self.assist_speed, self.assist_length_m)

    def turn_command(self) -> int:
        """ENABLE_LEFT / ENABLE_RIGHT near and through a turn of the route, DISABLE otherwise."""
        pose = self.poses.latest()
        if pose is None or len(self.tracker.route_1m) == 0:
            return TurnIndicatorsCommand.DISABLE
        direction = self.turns.direction(self.tracker.progress_m(np.array(pose[1:3])), self.speed)
        return {"left": TurnIndicatorsCommand.ENABLE_LEFT,
                "right": TurnIndicatorsCommand.ENABLE_RIGHT}.get(direction, TurnIndicatorsCommand.DISABLE)

    def on_turn_timer(self) -> None:
        cmd = TurnIndicatorsCommand()
        cmd.stamp = self.get_clock().now().to_msg()
        cmd.command = self.turn_command()
        self.pub_turn.publish(cmd)

    def on_report(self) -> None:
        if self.lanelets is None:
            self.get_logger().warn("waiting for /map/map_projector_info to read the map")
        lag = np.array(self.plan_lag_s) if self.plan_lag_s else np.zeros(1)
        enc = np.array(self.encode_ms) if self.encode_ms else np.zeros(1)
        self.get_logger().info(
            f"frames {self.n_frames}, plans {self.n_plans} ({self.n_assist} start assist); plan lag (sim) median {np.median(lag) * 1e3:.0f} ms "
            f"max {lag.max() * 1e3:.0f} ms; jpeg {np.median(enc):.1f} ms")
        self.plan_lag_s.clear()
        self.encode_ms.clear()
        self.n_assist = 0


def main() -> None:
    rclpy.init()
    node = LatentDriveBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
