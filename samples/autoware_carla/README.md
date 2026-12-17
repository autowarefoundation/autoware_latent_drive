# LatentDrive in closed loop on Autoware and CARLA 1.0

Autoware drives a CARLA 1.0 scenario with LatentDrive as its trajectory generator
([`autoware_latent_drive_bridge`](../../ros2/autoware_latent_drive_bridge)). The front camera LatentDrive reads
comes either from CARLA, or from a world model: NVIDIA's Cosmos3-Nano-Sim-Auto generates it from the simulated
scene, through carla_canvas and cosmos-canvas, and every simulation step waits for the generated frame (lockstep).

**Everything here is public**: the simulator, Autoware, the scenario runner, the model weights and the code.

| Component | Role | Source (version used) |
| --- | --- | --- |
| CARLA 1.0 (Unreal Engine 5.8) | simulator; publishes the sensors, `/clock` and the vehicle status on ROS 2 and applies Autoware's control itself | nightly build of 2026-12-15 (`CARLA_UE5_Latest`) |
| [Autoware](https://github.com/autowarefoundation/autoware) | the driving stack, ROS 2 Jazzy, rmw_zenoh | `cf234ae` (2026-12-14); [autoware_launch](https://github.com/autowarefoundation/autoware_launch) `3cdf4d2` + the bridge's [`autoware_launch.patch`](../../ros2/autoware_latent_drive_bridge/autoware_launch.patch) |
| [autoware_carla_interface_v2](https://github.com/autowarefoundation/autoware_carla_interface_v2) | spawns the sensor kit on the ego and enables it for ROS | `f5fc3e6` |
| [autoware_carla_scenario](https://github.com/autowarefoundation/autoware_carla_scenario) | scenario runner: ticks the world, launches Autoware, judges the run | 31.13.1 |
| [typesafe_carla](https://github.com/hakuturu583/typesafe_carla) | CARLA 1.0 client of the two above | 0.15.1 |
| [LatentDrive](https://huggingface.co/AutowareFoundation/latent_drive) | the planner: the one-camera model `camfront-rptw-lane2-e1.onnx` | v1.0.0 |
| [autoware_latent_drive](https://github.com/autowarefoundation/autoware_latent_drive) | `latentdrive_node` (TensorRT) and `autoware_latent_drive_bridge` | `d04dbfd` + this branch |
| *World-model camera only:* | | |
| [carla_canvas](https://github.com/autowarefoundation/carla_canvas) | renders the sensors it claims through a renderer service and publishes them on ROS 2; holds each tick until they are rendered | v0.4.0 |
| [cosmos-canvas](https://github.com/autowarefoundation/cosmos-canvas) | Cosmos3 renderers for carla_canvas (Sim-Auto) | `f9724b8` (with [#9](https://github.com/autowarefoundation/cosmos-canvas/pull/9)) |
| [Cosmos3-Nano-Sim-Auto](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto) | the world model | revision `c3fa137` |
| [FlashDreams](https://github.com/NVIDIA/flashdreams) | its inference engine | `5b23817` |
| [cosmos-framework](https://github.com/NVIDIA/cosmos-framework) | the world-scenario-map renderer that draws Sim-Auto's control frames (`.agents/skills/cookbooks/cosmos3/simulation/auto/wsm`) | `709ecd9` |
| [hdmap_generator](https://github.com/hakuturu583/hdmap_generator) (`roadgen`) | OpenDRIVE to the map the control frames are drawn from | 0.46 |

## The run

Town10HD_Opt, autoware_carla_scenario's `intersection_passing/straight` with background traffic: the ego starts on
lanelet 860 and drives through an intersection along 4503 to 1172.

```text
autoware_carla_scenario ── world.tick() ──► CARLA 1.0 ── LiDAR, /clock, vehicle status (ROS 2) ──► Autoware
   │ carla_canvas: Render, wait                 ▲                                                    │
   ▼                                            └──────────── control_cmd (ROS 2) ───────────────────┤
carla-canvas serve + cosmos-canvas Sim-Auto ── camera0 (ROS 2) ──► bridge ──► latentdrive_node ──────┘
   ▲ camera0 claimed by carla_canvas in autoware_carla_interface_v2
```

With CARLA's own camera, leave out carla_canvas and the renderer and use `sensor_kit_camera0.yaml`.

| Camera | Result | Simulated drive | Wall time per simulated second |
| --- | --- | --- | --- |
| CARLA, 1024 x 512, fov 62.1 | passed | 17.9 s | 1.46 (the same with ticks capped at real time) |
| Sim-Auto, 832 x 480, fov 120, lockstep | passed | 17.8 s | about 3 |

With the Sim-Auto camera, the same pipeline drove five Town10HD_Opt scenes of autoware_carla_scenario's
`intersection_passing`, the straight one above, two left turns and a right turn among them
(`scenario=intersection_passing/<kind>`, `ego.spawn_lanelet_id`, `scenario.expected_route_lanelet_ids`,
`ego.goal_lanelet_id` as below, `ego.goal_s=10.0`):

| Scene | Spawn lanelet (s) | Route | Goal lanelet | Result | Simulated drive |
| --- | --- | --- | --- | --- | --- |
| straight | 860 (3.0) | 4503, 1172 | 1172 | passed | 18.0 s |
| left turn | 4275 (16.61) | 9327, 3848 | 3848 | timed out (see below) | - |
| left turn | 8742 (31.13) | 9076, 783 | 783 | passed | 29.8 s |
| right turn | 1676 (51.76) | 9445, 4246 | 4246 | passed | 25.1 s |
| straight | 3468 (10.08) | 8163, 1942 | 1942 | passed | 17.5 s |

In the first left turn the ego slows in the junction and stops behind cross traffic that has stopped too
(`autoware_trajectory_modifier`'s obstacle stop), until the scenario times out; it depends on how the ego and the
background traffic meet, and the scene passed in two of four runs of this pipeline. In the turns the bridge signals
left or right from the approach on.

All runs on this page used start assist at 2 m/s (`latentdrive_start_assist_speed_mps:=2.0`, see the notes).
On three NVIDIA H100 GPUs (CARLA; Autoware with LatentDrive; the world model), at the simulation's 0.05 s step
with no real-time cap unless noted. LatentDrive planned at 10 Hz on every camera frame, about 3.6 ms per plan. GPU memory:
CARLA 14.9 GB, Autoware with LatentDrive 3.4 GB, the world model 32.9 GB. These are single runs; in four of
the five, Autoware's MRM went to comfortable stop at some point (see the bridge's limitations).

## Files

| File | |
| --- | --- |
| [`sensor_kit_camera0.yaml`](sensor_kit_camera0.yaml) | autoware_carla_interface_v2's default kit plus LatentDrive's camera0 from CARLA |
| [`sensor_kit_camera0_sim_auto.yaml`](sensor_kit_camera0_sim_auto.yaml) | the same with camera0 as Sim-Auto's front-wide camera (832 x 480, fov 120), for carla_canvas to claim |
| [`carla_canvas_sim_auto.yaml`](carla_canvas_sim_auto.yaml) | the carla_canvas configuration: Sim-Auto renders camera0 only |
| [`town10hd_opt_traffic_light_id_map.txt`](town10hd_opt_traffic_light_id_map.txt) | `traffic_light.id_map` for the interface on Town10HD_Opt |

## Running it

1. **Autoware.** A workspace with autoware_carla_interface_v2, `ros2/autoware_latent_drive` and
   `ros2/autoware_latent_drive_bridge` of this repository, and the bridge's `autoware_launch.patch` applied to
   autoware_launch.
   Build the one-camera engine with `scripts/build.sh models/onnx/latent_drive/camfront-rptw-lane2-e1.onnx`.
2. **ROS 2 middleware.** rmw_zenoh everywhere, with one router (`ros2 run rmw_zenoh_cpp rmw_zenohd`). On our
   hosts (no multicast on the loopback, socket buffers left at 212 KB without root) Cyclone DDS lost most camera
   frames; with Autoware's DDS settings it may work, which we did not try.
3. **CARLA.** `CarlaUnreal.sh --ros2 -rmw=zenoh -RenderOffScreen -carla-rpc-port=<port>`.
4. **World-model camera only: the renderer.** `carla-canvas serve` with `carla_canvas_sim_auto.yaml`, where
   cosmos-canvas, FlashDreams and rclpy (rmw_zenoh) are installed. cosmos-canvas generates only cameras that are
   exactly one of the model's cameras; that is why camera0 is 832 x 480 at fov 120.
5. **The scenario.** autoware_carla_scenario launches Autoware through its command launcher:

   ```bash
   scenario scenario=intersection_passing/straight map=town10hd_opt map.source=null map.directory=<Town10HD_Opt map> \
     server.port=<port> server.max_tick_rate_hz=null background_traffic.enabled=true \
     ego.entity=autoware ego.native_autoware_interface=true ego.vehicle_type=vehicle.lincoln.mkz \
     ego.spawn_lanelet_id=860 ego.spawn_s=3.0 "scenario.expected_route_lanelet_ids=[4503,1172]" \
     ego.goal_lanelet_id=1172 ego.goal_s=10.0 scenario.min_speed_kmh=null \
     autoware.boot_timeout_s=900 autoware.ready_timeout_ticks=12000 \
     autoware.launcher.type=command "autoware.launcher.command=[bash,<script that starts Autoware>,\"{scenario_bridge}\"]" \
     canvas.config=<carla_canvas_sim_auto.yaml>     # world-model camera only: the ticks wait for camera0
   ```

   The runner puts its bridge command in place of `{scenario_bridge}`; the script starts that command and
   `ros2 launch autoware_carla_interface_v2 autoware_carla_scenario.launch.xml` with

   ```text
   map_path:=<Town10HD_Opt map> data_path:=<autoware_data/ml_models> port:=<port>
   sensor_kit_file:=<sensor_kit_camera0[_sim_auto].yaml>
   planning_setting:=latentdrive latentdrive_engine:=<camfront-rptw-lane2-e1-mixed.engine>
   latentdrive_start_assist_speed_mps:=2.0
   traffic_light.id_map:=$(grep -v '^#' town10hd_opt_traffic_light_id_map.txt)
   ```

   and, for the world-model camera, `CARLA_CANVAS_CONFIG=<carla_canvas_sim_auto.yaml>` and
   `TYPESAFE_CARLA_SENSOR_PLUGIN=<carla_canvas's libcarla_canvas_plugin.so>` in its environment, so that the
   interface hands camera0 to carla_canvas.

## Notes

- **Start assist.** Autoware engages the ego at a standstill, and from a standstill the one-camera model plans to
  stay put. `latentdrive_start_assist_speed_mps:=2.0` follows the route centerline at 2 m/s until the ego reaches
  1.5 m/s; from there LatentDrive drives.
- **Traffic lights.** Without the id map the interface matches none of Town10's lights and Autoware holds at the
  first stop line. LatentDrive itself sees the lights only in the camera.
- **NVIDIA H100.** Autoware's CUDA packages are built for sm_75, 86, 87, 89, 110 and 120 but not sm_90: on an H100
  the LiDAR detector aborts its container and the ego never moves. Rebuild them with
  `-DCUDA_NVCC_FLAGS="-gencode;arch=compute_90,code=sm_90"`.
- **MRM.** Autoware's comfortable stop does not slow the ego in this pipeline; see the bridge's
  [limitations](../../ros2/autoware_latent_drive_bridge/README.md#limitations).
- LatentDrive is a research model; see the limitations on its
  [model card](https://huggingface.co/AutowareFoundation/latent_drive).
