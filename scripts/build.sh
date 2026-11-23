#!/usr/bin/env bash
# Build everything needed to run the samples: the library and its apps
# (build/), the unit tests, the autoware_latent_drive package (ros2/install/) and
# one backend artifact per ONNX export (models/engine/).
#
#   scripts/build.sh [onnx ...]
#
#   scripts/build.sh                                  # camfront3-rptw-lane2-e1.onnx, found under models/onnx/
#   scripts/build.sh models/onnx/single-camera/.../camfront-rptw-lane2-e1.onnx
#   SKIP_ROS=1 scripts/build.sh                       # no ROS install: library + engines only
#   LATENTDRIVE_BACKEND=MIGRAPHX scripts/build.sh MODEL.onnx
#
# TensorRT artifacts are <onnx name>-mixed.engine for fp16 (planner stage
# pinned to fp32) or <onnx name>-fp32.engine. MIGraphX artifacts are
# <onnx name>-<precision>.mxr. Build logs share the artifact basename.
# Existing artifacts are reused unless FORCE=1 or AMD metadata checks fail.
# Rebuild after changing the GPU or inference SDK. TensorRT builds take
# ~7 min for three views, ~1.5 min for one.
#
#   BUILD_DIR   CMake build directory, default <repo>/build
#   ENGINE_DIR  default <repo>/models/engine
#   SKIP_ROS    1: skip the colcon build
#   SKIP_TESTS  1: skip ctest
#   FORCE       1: rebuild engines that already exist
#   LATENTDRIVE_BACKEND  TENSORRT (default) or MIGRAPHX
#   PRECISION   fp16 (default) or fp32
#   BUILD_JOBS  CPU build parallelism, default nproc
set -eo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
BUILD_DIR=${BUILD_DIR:-$REPO/build}
ENGINE_DIR=${ENGINE_DIR:-$REPO/models/engine}
LATENTDRIVE_BACKEND=${LATENTDRIVE_BACKEND:-TENSORRT}
case "$LATENTDRIVE_BACKEND" in
  TENSORRT) APP=latentdrive-trt; EXTENSION=engine; PRECISION=${PRECISION:-fp16}; RECIPE=mixed
    [ "$PRECISION" != fp32 ] || RECIPE=fp32 ;;
  MIGRAPHX) APP=latentdrive-migraphx; EXTENSION=mxr; PRECISION=${PRECISION:-fp16}; RECIPE=$PRECISION ;;
  *) echo "LATENTDRIVE_BACKEND must be TENSORRT or MIGRAPHX" >&2; exit 1 ;;
esac
case "$PRECISION" in
  fp16|fp32) ;;
  *) echo "PRECISION must be fp16 or fp32" >&2; exit 1 ;;
esac
DEFAULT_ONNX_NAME=camfront3-rptw-lane2-e1.onnx
JOBS=${BUILD_JOBS:-$(nproc)}

step() { echo -e "\n=== $*"; }

# Check the ONNX files before spending minutes on the builds. The default is
# looked up by name anywhere under models/onnx/, whose layout varies by machine
ONNX=("$@")
if [ ${#ONNX[@]} -eq 0 ]; then
  default=$(find -L "$REPO/models/onnx" -name "$DEFAULT_ONNX_NAME" 2>/dev/null | head -1)
  [ -n "$default" ] || { echo "no $DEFAULT_ONNX_NAME under $REPO/models/onnx: pass the ONNX files to build" >&2; exit 1; }
  ONNX=("$default")
fi
for onnx in "${ONNX[@]}"; do
  [ -f "$onnx" ] || { echo "no ONNX at $onnx" >&2; exit 1; }
done

step "library and apps -> $BUILD_DIR"
cmake -S "$REPO/core" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DLATENTDRIVE_BACKEND="$LATENTDRIVE_BACKEND"
cmake --build "$BUILD_DIR" -j "$JOBS"

if [ "${SKIP_TESTS:-0}" != 1 ]; then
  step "unit tests"
  (cd "$BUILD_DIR" && ctest --output-on-failure)
fi

if [ "${SKIP_ROS:-0}" != 1 ]; then
  step "autoware_latent_drive -> $REPO/ros2/install"
  # ROS_DISTRO alone is no sign of a sourced ROS: the Autoware images set it
  if [ -z "${AMENT_PREFIX_PATH:-}" ]; then
    setup=/opt/ros/${ROS_DISTRO:-}/setup.bash
    [ -f "$setup" ] || setup=$(ls /opt/ros/*/setup.bash 2>/dev/null | head -1)
    [ -n "$setup" ] || { echo "no ROS 2 under /opt/ros (SKIP_ROS=1 to build without it)" >&2; exit 1; }
    # shellcheck disable=SC1090
    source "$setup"
  fi
  (cd "$REPO/ros2" && CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" colcon build \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DLATENTDRIVE_BACKEND="$LATENTDRIVE_BACKEND")
fi

mkdir -p "$ENGINE_DIR"
for onnx in "${ONNX[@]}"; do
  engine=$ENGINE_DIR/$(basename "$onnx" .onnx)-$RECIPE.$EXTENSION
  reusable=false
  if [ -f "$engine" ] && [ "${FORCE:-0}" != 1 ]; then
    reusable=true
    if [ "$LATENTDRIVE_BACKEND" = MIGRAPHX ]; then
      python3 - "$onnx" "$engine" "$PRECISION" "$REPO/config/model_preparation.json" <<'PY' || reusable=false
import hashlib, json, os, sys
from pathlib import Path

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

try:
    onnx, artifact, precision, registry_path = sys.argv[1:]
    tail_recipe = json.loads(Path(registry_path).read_text())["recipes"]["tail"]
    metadata = json.loads(Path(artifact + '.json').read_text())
    fused_routing = (metadata.get('architecture') == 'gfx950'
                     and metadata.get('offload_copy') is False
                     and metadata.get('model_preparation', {}).get('recipe') == tail_recipe)
    matrix_ops = 'dot,fused_dot,!convolution,!fused_convolution' if fused_routing else 'dot'
    defaults = {'MIGRAPHX_MLIR_USE_SPECIFIC_OPS': matrix_ops,
                'MIGRAPHX_GPU_OPTIONS': '{hip_graph:true}',
                'MIGRAPHX_DISABLE_PASSES': 'eliminate_common_subexpression,fuse_horizontal',
                'MIGRAPHX_GPU_COMPILE_PARALLEL': '4'}
    names = {*defaults, 'MIGRAPHX_DISABLE_MLIR', 'MIGRAPHX_SKIP_BENCHMARKING', 'MIGRAPHX_SET_GEMM_PROVIDER',
             'MIGRAPHX_ENABLE_HIP_GEMM_TUNING', 'MIGRAPHX_MLIR_TUNE_EXHAUSTIVE', 'MIGRAPHX_MLIR_TUNE_LIMIT'}
    expected = {name: os.environ.get(name, defaults.get(name)) for name in names}
    expected = {name: value for name, value in expected.items() if value is not None}
    valid = (metadata['schema'] == 'latentdrive-migraphx-v1' and metadata['backend'] == 'migraphx'
             and metadata['model_sha256'] == digest(onnx) and metadata['artifact_sha256'] == digest(artifact)
             and metadata['precision'] == precision and metadata['fast_math'] == (precision == 'fp16')
             and metadata.get('compile_environment', {}) == expected)
    if not valid:
        raise ValueError('model, artifact, precision, or compiler settings changed')
except (OSError, KeyError, ValueError) as error:
    print(f'Rebuild MIGraphX artifact: {error}', file=sys.stderr)
    sys.exit(1)
PY
    fi
  fi
  if [ "$reusable" = true ]; then
    step "engine $engine exists (FORCE=1 to rebuild)"
    continue
  fi
  step "engine $onnx -> $engine"
  start=$(date +%s)
  "$BUILD_DIR/bin/$APP" --mode=build-engine --prec="$PRECISION" \
    --onnx_file="$onnx" --engine_file="$engine" \
    2>&1 | tee "${engine%.*}.build.log"
  echo "built in $(( $(date +%s) - start )) s"
done

step "done"
echo "engines in $ENGINE_DIR:"
ls -1 "$ENGINE_DIR"/*.$EXTENSION
