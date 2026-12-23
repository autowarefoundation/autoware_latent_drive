# autoware_latent_drive_bridge

Runs LatentDrive as Autoware's trajectory generator, in closed loop. The planner itself is
[`latentdrive_node`](../autoware_latent_drive) (TensorRT) with a one-camera model from
[Hugging Face](https://huggingface.co/AutowareFoundation/latent_drive). `latentdrive_node` was written to replay
recorded drives; this package gives it the inputs a recording would have held, from a running Autoware, and hands
its plan back to Autoware's planning pipeline the same way the diffusion planner does.

```text
camera0 image ──► bridge ──► camera0 image_raw/compressed (JPEG) ──► latentdrive_node
mission route ──► bridge ──► route points (6, map frame) ─────────► latentdrive_node
                                                                          │ ~/plan (base_link)
                  bridge ◄────────────────────────────────────────────────┘
                    │ CandidateTrajectories (map frame)
                    ▼
       autoware_trajectory_modifier ──► /planning/trajectory_generator/trajectory
```

## What the bridge does

- **Camera.** A simulator publishes raw frames; each is JPEG-encoded onto the topic `latentdrive_node` reads.
- **Route points.** From `/planning/mission_planning/route` and the lanelet2 map, computed as the library's
  `StatusBuilder` does (`route_points.py`: doubled-back vertices dropped, resampled every metre, the ego projected
  near its previous projection, points 5, 10, 15, 20, 30 and 50 m ahead). They are stamped with the camera frame
  and published just before it, so the plan of that frame never waits for them.
- **Plan.** `latentdrive_node`'s `~/plan` (base_link, stamped with its frame) becomes map-frame
  `CandidateTrajectories` with speeds from finite differences, for `autoware_trajectory_modifier`.
- **Map.** The lanelet2 map is read as Autoware's map loader reads it, by the projector on
  `/map/map_projector_info`: a `Local` map from its nodes' `local_x` / `local_y`, an `MGRS`, `LocalCartesianUTM`,
  `LocalCartesian` or `TransverseMercator` map through Lanelet2 with the projector Autoware uses for that type
  (`lanelet_map.py`). A
  route that arrives first waits for the map.
- **Turn signals.** From the route lanelets' `turn_direction`, as behavior_path_planner signals at intersections
  (`turn_signal.py`): on from 3 s x speed + 30 m before a left or right turn (consecutive lanelets with the same
  direction are one turn; a lanelet's `turn_signal_distance` overrides the distance) until the end of the turn, on
  `/planning/turn_indicators_cmd` and in the candidate.
- **Start assist** (off by default). Autoware engages a stopped ego, and from a standstill the one-camera model
  plans to stay where it is. With `start_assist_speed_mps > 0`, while the ego is slower than
  `start_assist_until_mps` (1.5 m/s) the candidate follows the route centerline at that speed instead; past it,
  every candidate is LatentDrive's own plan.

`param_holder` stands in for `demo_nodes_cpp`'s `parameter_blackboard`, which the diffusion planner's launch starts
as `/planning/scenario_planning/velocity_smoother` and which the Autoware images do not ship.

## Topics

| direction | topic | type |
| --- | --- | --- |
| sub | `image_in` (`/sensing/camera/camera0/image`) | `sensor_msgs/Image` (bgr8, rgb8, bgra8, rgba8) |
| sub | `/localization/kinematic_state` | `nav_msgs/Odometry` |
| sub | `/map/map_projector_info` | `autoware_map_msgs/MapProjectorInfo` |
| sub | `/planning/mission_planning/route` | `autoware_planning_msgs/LaneletRoute` |
| sub | `plan_topic` (`latentdrive_node/plan`) | `nav_msgs/Path` |
| pub | `image_out` (`/sensing/camera/camera0/image_raw/compressed`) | `sensor_msgs/CompressedImage` |
| pub | `route_points_topic` (`/tensorrt_e2e/debug/latentdrive/route_points`) | `geometry_msgs/PoseArray` |
| pub | `output_trajectories` (`/planning/generator/latentdrive/candidate_trajectories`) | `autoware_internal_planning_msgs/CandidateTrajectories` |
| pub | `output_turn_indicators` (`/planning/turn_indicators_cmd`) | `autoware_vehicle_msgs/TurnIndicatorsCommand` (from the route's turns) |

Other parameters: `lanelet2_map_path` (required), `jpeg_quality` (95), `max_pose_gap_s` (0.1),
`start_assist_speed_mps` (0), `start_assist_until_mps` (1.5), `start_assist_length_m` (30).

## Launch

`launch/latentdrive_planner.launch.xml` starts `latentdrive_node`, the bridge and `autoware_trajectory_modifier`
(with `config/trajectory_modifier_latentdrive.param.yaml`) under
`/planning/trajectory_generator/neural_network_based_planner`, in place of the diffusion planner. It is included
from `autoware_launch` with `planning_setting:=latentdrive`; the change to `autoware_launch` (3cdf4d2) is
[`autoware_launch.patch`](autoware_launch.patch).

| argument | default | |
| --- | --- | --- |
| `latentdrive_engine` | (required) | engine of a one-camera model, built with `scripts/build.sh` |
| `latentdrive_lanelet2_map_path` | `$(var map_path)/lanelet2_map.osm` | |
| `latentdrive_camera_image` | `/sensing/camera/camera0/image` | the raw camera topic |
| `latentdrive_camera_compressed` | `/sensing/camera/camera0/image_raw/compressed` | |
| `latentdrive_max_rate_hz` | 10 | |
| `latentdrive_start_assist_speed_mps` | 0 (off) | |
| `latentdrive_out_video` | `$ROS_LOG_DIR/latentdrive_overlay.mp4` | the plan drawn on the camera; empty for none |

The modifier parameters are `autoware_planning_config`'s `trajectory_modifier.param.yaml` for the neural network
planner with the stop point fixer off: from a standstill the model plans a slow creep, which the fixer's
`force_stop_close_stopped_trajectories` turns into a stop every time, so the ego never starts. Obstacle and
traffic-light stops stay on.

## Limitations

- **Autoware's comfortable stop does not slow the ego.** In our closed-loop runs on CARLA 1.0 Autoware's MRM went to
  `COMFORTABLE_STOP` (after a localization warning, an AEB error or a trajectory-validation error) and stayed
  there, but the ego kept its speed. Autoware applies a comfortable stop as a velocity limit
  (`/planning/scenario_planning/max_velocity`), while the `autoware_trajectory_modifier` of this launch reads
  `/planning/scenario_planning/max_velocity_default` (its launch default). The emergency stop, applied by the
  control command gate, does stop the ego.
- **No stop at the goal.** The route runs to the end of its last lanelet, and nothing in this pipeline stops the
  ego at the mission's goal pose. A stop built into the candidate does not work here:
  `autoware_trajectory_modifier` raises the candidate's speeds to its own limit but keeps the final zero, and the
  planning validator then refuses the trajectory for its deceleration, so the ego stays where it is.
- **Camera only.** LatentDrive reads no objects, no LiDAR and no traffic-light recognition; other road users and
  lights reach it only through the camera, and Autoware's downstream checks (the obstacle and traffic-light stops of
  `autoware_trajectory_modifier`, the planning validator, AEB) act on its plan. See the
  [model card](https://huggingface.co/AutowareFoundation/latent_drive) for the model's own limitations.

## Build and test

In an Autoware workspace: the bridge needs Autoware's message packages and `autoware_trajectory_modifier` when it
runs. The unit tests need only numpy and pytest.

```bash
colcon build --packages-up-to autoware_latent_drive_bridge
cd ros2/autoware_latent_drive_bridge && python3 -m pytest test
```

A closed-loop example on CARLA 1.0, with the camera from CARLA or from a world model, is in
[`samples/autoware_carla`](../../samples/autoware_carla).
