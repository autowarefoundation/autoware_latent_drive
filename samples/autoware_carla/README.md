# LatentDrive in closed loop on Autoware and CARLA 1.0

Autoware drives a CARLA 1.0 scenario with LatentDrive as its trajectory generator
([`autoware_latent_drive_bridge`](../../ros2/autoware_latent_drive_bridge)). The front camera LatentDrive reads
comes either from CARLA, or from a world model: NVIDIA's Cosmos3-Nano-Sim-Auto generates it from the simulated
scene, through carla_canvas and cosmos-canvas, and every simulation step waits for the generated frame (lockstep).

**Everything here is public**: the simulator, Autoware, the scenario runner, the model weights and the code.

| Component | Role | Version tested |
| --- | --- | --- |
| CARLA 1.0 (Unreal Engine 5.8) | simulator; publishes the sensors, `/clock` and the vehicle status on ROS 2 and applies Autoware's control itself | the 1.0 release (`3ea1661`) |
| [Autoware](https://github.com/autowarefoundation/autoware) | the driving stack, ROS 2 Jazzy | `8cc36d2` (2026-12-17); [autoware_launch](https://github.com/autowarefoundation/autoware_launch) `f89b0ec6` + the bridge's [`autoware_launch.patch`](../../ros2/autoware_latent_drive_bridge/autoware_launch.patch) |
| [autoware_carla_interface_v2](https://github.com/autowarefoundation/autoware_carla_interface_v2) | spawns the sensor kit on the ego, enables it for ROS and publishes the traffic lights' states | `cd6ce14` |
| [autoware_carla_scenario](https://github.com/autowarefoundation/autoware_carla_scenario) | scenario runner: ticks the world, launches Autoware, judges the run | 31.13.1 |
| [typesafe_carla](https://github.com/hakuturu583/typesafe_carla) | CARLA 1.0 client of the two above | 0.15.1 |
| [LatentDrive](https://huggingface.co/AutowareFoundation/latent_drive) | the planner: the one-camera model `camfront-rptw-lane2-e1.onnx` | v1.0.0 |
| [autoware_latent_drive](https://github.com/autowarefoundation/autoware_latent_drive) | `latentdrive_node` (TensorRT) and `autoware_latent_drive_bridge` | this branch |
| *World-model camera only:* | | |
| [carla_canvas](https://github.com/autowarefoundation/carla_canvas) | renders the sensors it claims through a renderer service and publishes them on ROS 2; holds each tick until they are rendered | 0.4.0 |
| [cosmos-canvas](https://github.com/autowarefoundation/cosmos-canvas) | Cosmos3 renderers for carla_canvas (Sim-Auto); draws the traffic lights from Autoware's map in their states | `780883f` |
| [Cosmos3-Nano-Sim-Auto](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto) | the world model | revision `c3fa137` |
| [FlashDreams](https://github.com/NVIDIA/flashdreams) | its inference engine | `5b23817` |
| [NVIDIA/cosmos](https://github.com/NVIDIA/cosmos) | the world-scenario-map renderer that draws Sim-Auto's control frames (`skills/cosmos3-inference-simulation-auto/scripts/wsm`) | `0f3f45a` |
| [hdmap_generator](https://github.com/hakuturu583/hdmap_generator) (`roadgen`) | OpenDRIVE to the map the control frames are drawn from | 0.46 or later |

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

| Machine | Camera | Result | Simulated drive | Wall time per simulated second |
| --- | --- | --- | --- | --- |
| One NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB), as in [Running it](#running-it) | Sim-Auto, 832 x 480, fov 120, lockstep | passed | 17.8 s | 2.6 |
| Three NVIDIA H100 GPUs (CARLA; Autoware with LatentDrive; the world model), rmw_zenoh | CARLA, 1024 x 512, fov 62.1 | passed | 17.9 s | 1.46 (the same with ticks capped at real time) |
| The same | Sim-Auto, 832 x 480, fov 120, lockstep | passed | 17.8 s | 2.8 |

On the RTX PRO 6000 the run took 51 GB of GPU memory: CARLA 13–17 GB, Autoware with LatentDrive 3.5 GB, the world
model 33 GB. LatentDrive planned at 10 Hz on every camera frame, about 3.6 ms per plan. The H100 runs used Autoware
`cf234ae`, autoware_launch `3cdf4d2` and the CARLA 1.0 nightly build of 2026-12-15, at the simulation's 0.05 s step
with no real-time cap unless noted. The RTX PRO 6000 run used this directory's files as they are, the traffic-light
options and the caption included (2026-12-21; without the traffic-light options it took 18.1 s and 2.8 on 2026-12-18).
The H100 runs used an earlier caption and no traffic-light options; with them, the straight run passed there too.

On the H100s, the same pipeline drove five Town10HD_Opt scenes of autoware_carla_scenario's
`intersection_passing` with the Sim-Auto camera, the straight one above, two left turns and a right turn among them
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
These are single runs; in four of the five scenes, Autoware's MRM went to comfortable stop at some point (see the
bridge's limitations).

## Files

| File | |
| --- | --- |
| [`sensor_kit_camera0.yaml`](sensor_kit_camera0.yaml) | autoware_carla_interface_v2's default kit plus LatentDrive's camera0 from CARLA |
| [`sensor_kit_camera0_sim_auto.yaml`](sensor_kit_camera0_sim_auto.yaml) | the same with camera0 as Sim-Auto's front-wide camera (832 x 480, fov 120), for carla_canvas to claim |
| [`carla_canvas_sim_auto.yaml`](carla_canvas_sim_auto.yaml) | the carla_canvas configuration: Sim-Auto renders camera0 only, with the traffic lights from Autoware's map in the states the interface publishes |

## Running it

On one workstation with an NVIDIA GPU of about 52 GB free memory and driver R580 or later, with
[Autoware on CARLA 1.0](https://docs.autoware.org/main/simulation/digital-twin-simulation/carla-1-0-tutorial/)
(the "CARLA 1.0 page" below) set up: its dev container, workspace, map, autoware_carla_scenario and CARLA. The
middleware is the dev container's Cyclone DDS; Autoware runs in the containers that autoware_carla_scenario's docker
launcher starts.

1. **This repository in the workspace.** Before building as on the CARLA 1.0 page, add it and apply the bridge's
   patch to autoware_launch:

   ```bash
   cd ~/autoware/src
   git clone https://github.com/autowarefoundation/autoware_latent_drive.git
   cd ~/autoware/src/launcher/autoware_launch
   git apply ~/autoware/src/autoware_latent_drive/ros2/autoware_latent_drive_bridge/autoware_launch.patch
   ```

   After the build, download the one-camera model on the host (the dev container has no `hf`) and build its
   TensorRT engine in the dev container:

   ```bash
   cd ~/autoware/src/autoware_latent_drive
   hf download AutowareFoundation/latent_drive --revision v1.0.0 \
     --include camfront-rptw-lane2-e1.onnx --local-dir models/onnx/latent_drive
   # in the dev container:
   scripts/build.sh models/onnx/latent_drive/camfront-rptw-lane2-e1.onnx
   ```

   Copy this directory's YAML files to `~/autoware_data/`, which the containers see as `/home/aw/autoware_data/`.

2. **World-model camera only: the renderer**, on the host, in a Python environment of its own on top of FlashDreams.
   FlashDreams builds an AV1 codec and needs `yasm`.

   ```bash
   hf download nvidia/Cosmos3-Nano-Sim-Auto --revision c3fa1378e93710242501a6288d7c9e7c9084a580 \
     --local-dir ~/autoware_data/cosmos3/Cosmos3-Nano-Sim-Auto
   mkdir -p ~/autoware_simulation && cd ~/autoware_simulation
   git clone https://github.com/NVIDIA/flashdreams.git
   git -C flashdreams checkout 5b23817
   (cd flashdreams && uv sync --frozen --inexact --python 3.12 \
     --package flashdreams-cosmos3-nano-sim-auto --package flashdreams --group cuda13)
   git clone https://github.com/autowarefoundation/cosmos-canvas.git
   git -C cosmos-canvas checkout 780883f
   git clone --filter=blob:none --sparse https://github.com/NVIDIA/cosmos.git
   git -C cosmos checkout 0f3f45a
   git -C cosmos sparse-checkout set skills/cosmos3-inference-simulation-auto/scripts/wsm
   uv venv -p flashdreams/.venv/bin/python canvas-venv
   SP=canvas-venv/lib/python3.12/site-packages
   echo "import site; site.addsitedir('$PWD/flashdreams/.venv/lib/python3.12/site-packages')" > $SP/zz_flashdreams.pth
   printf '%s\n' $PWD/cosmos/skills/cosmos3-inference-simulation-auto/scripts/wsm $PWD/cosmos-canvas \
     > $SP/cosmos_canvas_src.pth
   uv pip install -p canvas-venv/bin/python 'carla-canvas[ros]==0.4.0' 'roadgen>=0.46' 'moderngl>=5.10' 'python-pycg>=0.7' \
     mpire minio 'shapely>=2.1' hydra-core omegaconf termcolor webdataset trimesh imageio matplotlib pyquaternion ray
   ```

   Put the model's directory in `~/autoware_data/carla_canvas_sim_auto.yaml` (`checkpoint`, an absolute path); its
   `lanelet2_map` is the Town10HD_Opt map of the CARLA 1.0 page. Then start the renderer with the dev container's Cyclone DDS settings (`~/cyclonedds.xml`, copied on the CARLA 1.0
   page); without them, camera0 never reaches Autoware. Leave it running across scenarios:

   ```bash
   cd ~/autoware_simulation
   CYCLONEDDS_URI=file://$HOME/cyclonedds.xml \
     canvas-venv/bin/carla-canvas serve --config ~/autoware_data/carla_canvas_sim_auto.yaml
   ```

3. **CARLA**, as on the CARLA 1.0 page (Start CARLA).

4. **The scenario.** From autoware_carla_scenario's checkout, install carla_canvas for the runner, copy its plugin
   for the interface, and run:

   ```bash
   cd ~/autoware_carla_scenario
   uv pip install carla-canvas==0.4.0
   cp $(uv run --no-sync python -c "import carla_canvas, os; print(os.path.dirname(carla_canvas.__file__))")/_native/libcarla_canvas_plugin.so \
     ~/autoware_data/
   uv run --no-sync scenario \
     scenario=intersection_passing/straight map=town10hd_opt \
     ego.spawn_lanelet_id=860 ego.spawn_s=3.0 \
     'scenario.expected_route_lanelet_ids=[4503,1172]' \
     ego.goal_lanelet_id=1172 ego.goal_s=10.0 \
     ego.vehicle_type=vehicle.lincoln.mkz \
     ego.entity=autoware ego.native_autoware_interface=true \
     background_traffic.enabled=true scenario.min_speed_kmh=null \
     server.max_tick_rate_hz=null autoware.boot_timeout_s=900 autoware.ready_timeout_ticks=12000 \
     canvas.config=$HOME/autoware_data/carla_canvas_sim_auto.yaml \
     autoware.launcher.type=docker \
     autoware.launcher.workspace=$HOME/autoware \
     autoware.launcher.build=never \
     +autoware.launcher.env.CARLA_CANVAS_CONFIG=/home/aw/autoware_data/carla_canvas_sim_auto.yaml \
     +autoware.launcher.env.TYPESAFE_CARLA_SENSOR_PLUGIN=/home/aw/autoware_data/libcarla_canvas_plugin.so \
     'autoware.launcher.launch=[autoware_carla_interface_v2,autoware_carla_scenario.launch.xml,"map_path:=/home/aw/autoware_data/maps/autoware_maps/Town10HD_Opt","sensor_kit_file:=/home/aw/autoware_data/sensor_kit_camera0_sim_auto.yaml","planning_setting:=latentdrive","latentdrive_engine:=/home/aw/autoware/src/autoware_latent_drive/models/engine/camfront-rptw-lane2-e1-mixed.engine","latentdrive_start_assist_speed_mps:=2.0"]'
   ```

   `canvas.config` makes each tick wait until camera0 has been generated and published, and the two
   `autoware.launcher.env` settings make the interface hand camera0 to carla_canvas. With CARLA's own camera, leave
   out those three and the renderer, and use `sensor_kit_camera0.yaml` (this was run on the H100s, not on the
   workstation).

   The run passes in about 18 simulated seconds. In Autoware's log, the interface logs
   `rendering with 'cosmos3' 0.1.0 (carla_canvas 0.4.0)` and `Traffic lights: 15 of 15 assigned to Autoware groups`,
   and the bridge reports 100 frames and 100 plans per 10 simulated seconds. The renderer logs
   `traffic lights: 43 heads from ...lanelet2_map.osm`,
   `traffic-light states from /perception/traffic_light_recognition/external/traffic_signals (DDS domain 0, 30 groups)`
   and, once the interface publishes, the heads' states (`traffic-light heads: 43 green_solid`).

## Notes

- **Start assist.** Autoware engages the ego at a standstill, and from a standstill the one-camera model plans to
  stay put. `latentdrive_start_assist_speed_mps:=2.0` follows the route centerline at 2 m/s until the ego reaches
  1.5 m/s; from there LatentDrive drives.
- **Traffic lights.** The interface publishes CARLA's light states to Autoware, which stops at red lights. With
  `lanelet2_map` and `traffic_light_states`, the world model draws the lights' heads where Autoware's map has them,
  in those states (cosmos-canvas reads the topic over Cyclone DDS). LatentDrive sees the lights only in the camera:
  at 832 x 480 a head at the far side of a junction is about 10 px tall and rarely shows its colour.
- **After a reboot**, start the dev container before CARLA: it turns on multicast on the host's loopback, which
  Cyclone DDS needs. Without it, most Autoware processes exit at launch with
  `Failed to find a free participant index for domain 0`.
- **CARLA nightly builds.** With a nightly build of `ue58-dev` instead of the 1.0 release, set
  `TYPESAFE_CARLA_CARLA_REF=ue58-dev` for the runner and `+autoware.launcher.env.TYPESAFE_CARLA_CARLA_REF=ue58-dev`
  for Autoware; otherwise the runner repeats `std::bad_array_new_length`.
- **Hosts without root.** On the H100 hosts (no multicast on the loopback, socket buffers at 212 KB) Cyclone DDS lost
  most camera frames; there, rmw_zenoh with one router carried them, and the renderer used `ros.backend: rclpy`.
- **NVIDIA H100.** Autoware's CUDA packages are built for sm_75, 86, 87, 89, 110 and 120 but not sm_90: on an H100
  the LiDAR detector aborts its container and the ego never moves. Rebuild them with
  `-DCUDA_NVCC_FLAGS="-gencode;arch=compute_90,code=sm_90"`.
- **MRM.** Autoware's comfortable stop does not slow the ego in this pipeline; see the bridge's
  [limitations](../../ros2/autoware_latent_drive_bridge/README.md#limitations).
- LatentDrive is a research model; see the limitations on its
  [model card](https://huggingface.co/AutowareFoundation/latent_drive).
