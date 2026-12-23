# autoware_latent_drive

C++ inference for **LatentDrive**, a camera-only end-to-end planner: the last 2 s of front-camera
video, six points along the route and the ego motion in, a 4 s ego trajectory out, at 10 Hz. A library with
no ROS dependency, an offline sample and a ROS 2 node that replays a rosbag and draws the plan on the front
camera.

TensorRT is the default backend for NVIDIA GPUs. The optional ROCm/MIGraphX backend supports AMD
MI350X/MI350P (`gfx950`) and Radeon AI Pro R9700S (`gfx1201`). Both use the same planner API and samples;
select the backend at build time.

**LatentDrive is built on a latent world model.** Its video encoder is a V-JEPA ViT-L, a self-supervised world
model that learns how driving scenes look and evolve by predicting masked parts of the video in its own latent
space rather than in pixels, pretrained on driving video. The planner plans in that latent space: a small
planning head reads the world model's latent features of the camera frames together with the route and the ego
state, with no object detection or tracking in between.

<p align="center">
  <img src="docs/latent_drive_scenes.png" width="100%" alt="Six scenes with the plan projected on the front camera">
</p>

<p align="center">
  <img src="docs/demo.gif" width="640" alt="Open-loop replay of the six scenes, at twice the speed">
</p>

Open-loop replays of recorded drives with the three-camera model, every 10 Hz frame shown at 2x (the full
video is on [Hugging Face](https://huggingface.co/AutowareFoundation/latent_drive)). The ribbon is the plan,
green (now) to red (+4 s); it is drawn, not executed.

## Models

The models are on Hugging Face: [`AutowareFoundation/latent_drive`](https://huggingface.co/AutowareFoundation/latent_drive).

| Model | Cameras | File |
| --- | --- | --- |
| Three cameras | front, front-left, front-right | `camfront3-rptw-lane2-e1.onnx` |
| One camera | front | `camfront-rptw-lane2-e1.onnx` |

Both backends use these ONNX models. Build TensorRT engines (`.engine`) or MIGraphX artifacts (`.mxr`
with a `.mxr.json` sidecar) locally for the GPU and inference SDK that will run them.

## Quick start

Download the shared models first, then follow the NVIDIA or AMD build instructions below.

```bash
git clone https://github.com/autowarefoundation/autoware_latent_drive.git
cd autoware_latent_drive
pip install -U huggingface_hub
hf download AutowareFoundation/latent_drive --revision v1.0.0 --local-dir models/onnx/latent_drive \
  --exclude "media/*" --exclude replay.mp4
```

### NVIDIA (TensorRT, default)

Needs an NVIDIA GPU, Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Everything runs in the public Autoware development image `core-devel-cuda-jazzy` (ROS 2 jazzy, CUDA 13.0,
TensorRT 10.13). CUDA 13.0 needs NVIDIA driver 580 or newer on the host.

```bash
# a shell in the container, this repository at /workspace and a rosbag at /bag
docker pull ghcr.io/autowarefoundation/autoware:core-devel-cuda-jazzy
xhost +local:docker                                          # for the replay window
IMAGE=ghcr.io/autowarefoundation/autoware:core-devel-cuda-jazzy BAG=/path/to/rosbag ./docker/run.sh
```

The image runs the shell as the user `aw`. `docker/run.sh` gives `aw` your user and group ID, so you can write to this repository from the container.

In the container, build the library, the ROS 2 node and the engines (`models/engine/<name>-mixed.engine`):

```bash
scripts/build.sh                                                        # three cameras, ~7 min
scripts/build.sh models/onnx/latent_drive/camfront-rptw-lane2-e1.onnx   # one camera, ~1.5 min
```

A `build/` configured before `CMakeLists.txt` moved to `core/` makes CMake stop with "does not match the source". Delete it once.

### AMD (ROCm/MIGraphX)

Follow the [ROCm build and usage guide](docs/rocm.md) for the AMD Docker image, core and ROS builds
with `-DLATENTDRIVE_BACKEND=MIGRAPHX`, and model compilation. It uses Core SDK 10.2 and MIGraphX 2.19
on `gfx950` or `gfx1201`, with Docker and a compatible AMD GPU driver on the host.
Rotary model preparation is optional.

## Run

The examples below use the NVIDIA build and `.engine` paths. For AMD, use the binaries and `.mxr`
artifacts from the [ROCm guide](docs/rocm.md). When using `samples/rosbag/run_replay.sh` with the AMD
ROS build, set `INSTALL` to its install directory (for example, `export INSTALL="$PWD/ros2/install-rocm"`).

Both samples need a rosbag recorded on a LatentDrive run: the cameras (`camera0`, `camera3`, `camera4`),
`/localization/kinematic_state`, `/localization/acceleration`, `/tf_static`, the front `camera_info` and the
route points the vehicle fed its model (`/tensorrt_e2e/debug/latentdrive/route_points`).

**Rosbag replay** ([`samples/rosbag`](samples/rosbag)): play the bag, plan on every front frame and draw the plan
on the front camera, in a window and an mp4.

The NVIDIA image uses CycloneDDS, which needs the [DDS settings of Autoware](https://docs.autoware.org/main/installation/additional-settings-for-developers/network-configuration/dds-settings/) on the host. The replay is made for Fast DDS, which needs no host settings. Select it before the replay:

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
samples/rosbag/prepare_bag.sh /bag bags/my_bag            # once per bag: a playable copy (symlinks + metadata.yaml)
samples/rosbag/run_replay.sh bags/my_bag models/engine/camfront3-rptw-lane2-e1-mixed.engine \
  start_offset:=60 out_video:=bags/my_bag/replay.mp4
```

Add `show_window:=false` without a display. On a laptop GPU, `rate:=0.5` keeps every plan.

**Offline clip** ([`samples/sample_data`](samples/sample_data)): cut a clip out of the bag on the host, then plan
on it through the library API alone, no ROS.

```bash
# on the host (needs uv)
uv run --with mcap --with mcap-ros2-support --with numpy --with opencv-python-headless \
  python3 samples/sample_data/export_clip.py /path/to/rosbag clips/my_clip --start 60 --duration 30
# in the container
build/bin/latentdrive-sample-clip --engine_file=models/engine/camfront3-rptw-lane2-e1-mixed.engine \
  --clip_dir=clips/my_clip --out_video=clips/my_clip/replay.mp4
```

## Model contract

| Tensor | Shape | Content |
| --- | --- | --- |
| `video` | `[1, 3, 3, 4, 256, 512]` (three cameras) or `[1, 3, 4, 256, 512]` (one) | 4 frames per view, 0.5 s apart, oldest first; centre-cropped to 2:1, resized, ImageNet-normalized. Views: front, front-left, front-right |
| `status` | `[1, 16]` | route points 5, 10, 15, 20, 30, 50 m ahead (x/10, y/10, ego frame), then v_fwd, v_left, a_fwd, a_left |
| `plan` | `[1, 40, 3]` | x forward, y left [m], heading [rad] in the ego frame, 0.1 s … 4.0 s |

The view count, the route point count and the waypoint count are read from the model artifact, so one binary
per backend serves both published checkpoints.

## More

- [`docs/rocm.md`](docs/rocm.md): AMD backend build and usage on
  MI350X/MI350P (`gfx950`) and R9700S (`gfx1201`), using ROCm 10.2
  and MIGraphX 2.19
- [`docs/details.md`](docs/details.md): native build, the `latentdrive-trt` binary, the input contract in
  detail, the status builder, the library API and the code layout
- [`samples/rosbag`](samples/rosbag), [`samples/sample_data`](samples/sample_data),
  [`ros2/autoware_latent_drive`](ros2/autoware_latent_drive): the samples and the ROS 2 node
- [`ros2/autoware_latent_drive_bridge`](ros2/autoware_latent_drive_bridge) and
  [`samples/autoware_carla`](samples/autoware_carla): LatentDrive as Autoware's trajectory generator, in closed
  loop on CARLA 1.0 with the camera from CARLA or from a world model
- [Hugging Face model card](https://huggingface.co/AutowareFoundation/latent_drive): training, limitations

This is a research model: it is not a certified driving system and must not control a vehicle on public roads.
