# ROCm backend

The MIGraphX backend uses the same synchronous planner API as TensorRT.
TensorRT remains the default backend.

The AMD backend has been tested on MI350X and MI350P (`gfx950`) and Radeon AI
Pro R9700S (`gfx1201`) with Core SDK 10.2.0-2, MIGraphX 2.19.0-1, and ROS 2 Jazzy.
All three devices passed FP32 and FP16 numerical comparisons. MI350X and R9700S
passed recorded ROS replay checks; MI350P passed repeated offline sample checks.
Performance depends on the device, model, and compiler options;
R9700S was slower than MI350X in our measurements. These results do not establish
closed-loop driving accuracy.

## Build

Build the pinned image from the repository root. The `ros` target adds ROS 2
Jazzy. The default GPU architecture is `gfx950`; use
`--build-arg GPU_ARCH=gfx1201` for R9700S.

```bash
docker build -f docker/Dockerfile.rocm --target core -t latentdrive-rocm:10.2 .
docker build -f docker/Dockerfile.rocm --target ros -t latentdrive-rocm:10.2-jazzy .
```

Mount the checkout and a data directory:

```bash
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  -v "$PWD:/workspace" -v /path/to/data:/data -w /workspace \
  latentdrive-rocm:10.2-jazzy
```

The image pins Core SDK 10.2.0-2 and MIGraphX 2.19.0-1 in separate prefixes.
It installs the target runtime before development packages so APT does not
install runtimes for every architecture. Explicit `core-10.2` paths select the
pinned SDK instead of the older SDK retained by the base image.

Inside the image:

```bash
cmake -S core -B build-rocm/core -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLATENTDRIVE_BACKEND=MIGRAPHX
cmake --build build-rocm/core -j "$(nproc)"
ctest --test-dir build-rocm/core --output-on-failure
source /opt/ros/jazzy/setup.bash
cd ros2
CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" colcon build \
  --build-base build-rocm --install-base install-rocm \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DLATENTDRIVE_BACKEND=MIGRAPHX
cd ..
```

AMD builds produce `latentdrive-migraphx`; default builds produce
`latentdrive-trt`. The library, sample, and planner interface are shared.
For CPU tests without either inference SDK, configure with
`-DLATENTDRIVE_BUILD_INFERENCE=OFF`.

## Compile and run

Compile a model and run the sample:

```bash
build-rocm/core/bin/latentdrive-migraphx --mode=build-engine --prec=fp16 \
  --onnx_file=/data/model.onnx --engine_file=/data/model-fp16.mxr
build-rocm/core/bin/latentdrive-sample-clip \
  --engine_file=/data/model-fp16.mxr --clip_dir=/data/clip \
  --output_dir=/data/plans
```

Use the existing [clip export instructions](../samples/sample_data/README.md)
to prepare recorded input. The [ROS 2 sample](../ros2/autoware_latent_drive/README.md)
accepts the AMD artifact through the same `engine_file` parameter.

Each `.mxr` needs its `.mxr.json` sidecar. The loader checks the artifact hash,
SDK/runtime versions, GPU architecture, and IO contract. Rebuild after these
change. The manifest also records source ONNX hash, precision, and compiler
settings. `scripts/build.sh` checks model/artifact hashes, precision, and
compiler options before reusing AMD artifacts; use `FORCE=1` to rebuild.
Keep build directories separate for each backend.

`--prec=fp16` uses standard MIGraphX FP16 conversion with FP32 IO and enables
`fast_math`. `--prec=fp32` uses strict math. Both use these compiler defaults:

- `MIGRAPHX_MLIR_USE_SPECIFIC_OPS=dot`. On `gfx950` with the rotary64-tail
  preparation and `--device_io`, this becomes
  `dot,fused_dot,!convolution,!fused_convolution` to use fused MLIR matrices
  and MIOpen convolution. The SDK's attention profitability gate stays enabled.
- `MIGRAPHX_DISABLE_PASSES=eliminate_common_subexpression,fuse_horizontal`:
  avoid slow CSE traversal and retain useful matrix/pointwise fusion.
- `MIGRAPHX_GPU_OPTIONS={hip_graph:true}`: use native HIP graph replay.
- `MIGRAPHX_GPU_COMPILE_PARALLEL=4`: limit compiler concurrency.

Explicit environment overrides are honored and recorded in the manifest.
Add `--exhaustive_tune` to test more kernel and GEMM candidates during artifact
compilation; this can increase build time substantially. Compare numerical
outputs and timings before selecting different compiler options.

MIGraphX owns host-buffer registration in the default offload mode. With
`--device_io`, the planner owns pinned host and device buffers. Both modes
synchronize before returning a trajectory.

## Optional rotary preparation

`scripts/prepare_migraphx_onnx.py` combines adjacent rotary chunks while
preserving their arithmetic order. No preparation is applied by default.
It accepts only the two published models recorded in
[`config/model_preparation.json`](../config/model_preparation.json), and checks
the exact derived-model hashes and replacement counts before writing.

The default recipe is `latentdrive-rotary60-v1`. The optional
`--recipe=latentdrive-rotary64-tail-v1` includes the four untouched tail features
in the combined operation; use it with `--device_io` to enable fused matrix
routing on `gfx950`.

Run on CPU using [uv](https://docs.astral.sh/uv/), as in the clip export workflow.
NumPy and ONNX are pinned because the expected graph hashes depend on serialization:

```bash
uv run --python 3.12 --with numpy==2.2.6 --with onnx==1.19.1 \
  python3 scripts/prepare_migraphx_onnx.py \
  /data/model.onnx /data/model-rotary.onnx
uv run --python 3.12 --with numpy==2.2.6 --with onnx==1.19.1 \
  --with onnxruntime==1.32.0 python3 tests/test_model_preparation.py
```

The command requires Python 3.11 or later and refuses existing output paths.
Keep the generated `.onnx.rewrite.json` next to the ONNX file. The MIGraphX
builder validates and copies that provenance into the artifact manifest;
`model_sha256` remains the actual derived-model hash.

The registry is the single source for source hashes, recipe identifiers,
replacement counts, and expected output hashes. Python reads it directly and
CMake embeds it in C++, so binaries need no runtime registry file. When adding
a model or recipe, establish its numerical equivalence and exact serialized
hash before updating the registry. Generate comparison references from the
original published ONNX rather than the prepared graph.

The CPU preparation test checks the rewritten graph against independent NumPy
results and the original ONNX, including signed-zero tails and nodes with
external consumers. CTest also runs it when the selected Python interpreter
has NumPy, ONNX, and ONNX Runtime installed; otherwise CMake reports the skip.
