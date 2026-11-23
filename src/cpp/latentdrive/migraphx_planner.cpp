#include <algorithm>
#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>

#include "migraphx_support.hpp"
#include "planner.hpp"

namespace model::planner {

class MigraphxPlanner final : public Planner {
 public:
  MigraphxPlanner()                                   = default;
  MigraphxPlanner(const MigraphxPlanner &)            = delete;
  MigraphxPlanner &operator=(const MigraphxPlanner &) = delete;
  ~MigraphxPlanner() override {
    const auto cleanup = [](hipError_t result) {
      if (result != hipSuccess) LOGE("HIP cleanup failed: %s", hipGetErrorString(result));
    };
    if (stream_) cleanup(hipStreamSynchronize(stream_));
    if (loaded_) {
      try {
        program_.experimental_get_context().finish();
      } catch (const std::exception &error) {
        LOGE("MIGraphX teardown: %s", error.what());
      }
    }
    for (void *buffer : {device_video_, device_status_, device_plan_})
      if (buffer) cleanup(hipFree(buffer));
    if (device_io_) {
      for (float *buffer : {host_video_, host_status_, host_plan_})
        if (buffer) cleanup(hipHostFree(buffer));
    }
    if (stream_) cleanup(hipStreamDestroy(stream_));
  }

  void Init(const std::string &path) {
    std::ifstream file(path + ".json");
    const auto    metadata = nlohmann::json::parse(file);
    device_io_             = !metadata.at("offload_copy").get<bool>();
    if (metadata.at("schema") != "latentdrive-migraphx-v1" || metadata.at("backend") != "migraphx" ||
        metadata.at("architecture") != migraphx_support::Architecture() ||
        metadata.at("migraphx_version") != LATENTDRIVE_MIGRAPHX_VERSION ||
        metadata.at("hip_runtime_version") != migraphx_support::RuntimeVersion() ||
        (device_io_ && metadata.at("output_parameter") != "main:#output_0") ||
        metadata.at("artifact_sha256") != migraphx_support::Sha256(path)) {
      throw std::runtime_error("artifact manifest mismatch; rebuild with this SDK and GPU");
    }
    program_  = migraphx::load(path.c_str());
    loaded_   = true;
    contract_ = migraphx_support::Validate(program_, device_io_);
    if (metadata.at("video_shape") != contract_.video.lengths() ||
        metadata.at("status_shape") != contract_.status.lengths() ||
        metadata.at("plan_shape") != contract_.plan.lengths()) throw std::runtime_error("artifact IO mismatch");
    if (device_io_) {
      migraphx_support::HipCheck(hipHostMalloc(reinterpret_cast<void **>(&host_video_), contract_.video.bytes()), "allocate pinned video");
      migraphx_support::HipCheck(hipHostMalloc(reinterpret_cast<void **>(&host_status_), contract_.status.bytes()), "allocate pinned status");
      migraphx_support::HipCheck(hipHostMalloc(reinterpret_cast<void **>(&host_plan_), contract_.plan.bytes()), "allocate pinned plan");
      migraphx_support::HipCheck(hipMalloc(&device_video_, contract_.video.bytes()), "allocate device video");
      migraphx_support::HipCheck(hipMalloc(&device_status_, contract_.status.bytes()), "allocate device status");
      migraphx_support::HipCheck(hipMalloc(&device_plan_, contract_.plan.bytes()), "allocate device plan");
      std::fill(host_video_, host_video_ + VideoNumel(), 0.0f);
      std::fill(host_status_, host_status_ + StatusDim(), 0.0f);
      migraphx_support::HipCheck(hipMemcpy(device_video_, host_video_, contract_.video.bytes(), hipMemcpyHostToDevice), "initialize video");
      migraphx_support::HipCheck(hipMemcpy(device_status_, host_status_, contract_.status.bytes(), hipMemcpyHostToDevice), "initialize status");
      inputs_.add("main:#output_0", migraphx::argument{contract_.plan, device_plan_});
    } else {
      // MIGraphX registers mapped host inputs itself; these must stay pageable.
      video_.resize(VideoNumel());
      status_.resize(StatusDim());
      host_video_  = video_.data();
      host_status_ = status_.data();
    }
    inputs_.add(kVideoTensorName, migraphx::argument{contract_.video, device_io_ ? device_video_ : host_video_});
    inputs_.add(kStatusTensorName, migraphx::argument{contract_.status, device_io_ ? device_status_ : host_status_});
    // Initialize lazy library handles before native HIP graph capture. MIGraphX
    // bypasses capture on the default stream and restores its stream afterward.
    program_.run_async(inputs_, static_cast<hipStream_t>(nullptr));
    migraphx_support::HipCheck(hipDeviceSynchronize(), "MIGraphX initialization warmup");
    if (device_io_) migraphx_support::HipCheck(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "create device IO stream");
    LOG("Loaded MIGraphX %s (%d views, status [1,%d], %d waypoints, %s)",
        path.c_str(), NumViews(), StatusDim(), NumWaypoints(), metadata.at("precision").get<std::string>().c_str());
  }

  common::Trajectory Forward(const float *video, const std::vector<float> &status) override {
    if (!video) return {};
    if (video != host_video_) std::memcpy(host_video_, video, VideoNumel() * sizeof(float));
    return ForwardPrepared(status);
  }

  common::Trajectory ForwardPrepared(const std::vector<float> &status) override {
    try {
      if (status.size() != static_cast<std::size_t>(StatusDim()) ||
          !std::all_of(status.begin(), status.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("invalid status size or values");
      }
      std::memcpy(host_status_, status.data(), status.size() * sizeof(float));
      if (device_io_) {
        migraphx_support::HipCheck(hipMemcpyAsync(device_video_, host_video_, contract_.video.bytes(), hipMemcpyHostToDevice, stream_), "copy video to GPU");
        migraphx_support::HipCheck(hipMemcpyAsync(device_status_, host_status_, contract_.status.bytes(), hipMemcpyHostToDevice, stream_), "copy status to GPU");
      }
      const auto output = device_io_ ? program_.run_async(inputs_, stream_) : program_.eval(inputs_);
      if (!device_io_) program_.experimental_get_context().finish();
      if (output.size() != 1 || output[0].get_shape().lengths() != contract_.plan.lengths() ||
          output[0].get_shape().type() != migraphx_shape_float_type) throw std::runtime_error("invalid output contract");
      std::vector<float> values;
      if (device_io_) {
        migraphx_support::HipCheck(hipMemcpyAsync(host_plan_, output[0].data(), contract_.plan.bytes(), hipMemcpyDeviceToHost, stream_), "copy plan from GPU");
        migraphx_support::HipCheck(hipStreamSynchronize(stream_), "synchronize plan");
        values.assign(host_plan_, host_plan_ + contract_.plan.elements());
      } else
        values = output[0].as_vector<float>();
      if (values.size() != contract_.plan.elements() ||
          !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("invalid trajectory values");
      }
      common::Trajectory plan(NumWaypoints());
      for (std::size_t i = 0; i < plan.size(); ++i) plan[i] = {values[3 * i], values[3 * i + 1], values[3 * i + 2]};
      return plan;
    } catch (const std::exception &error) {
      LOGE("MIGraphX inference failed: %s", error.what());
      if (stream_) {
        const auto result = hipStreamSynchronize(stream_);
        if (result != hipSuccess) LOGE("HIP synchronization after failure: %s", hipGetErrorString(result));
      }
      try {
        program_.experimental_get_context().finish();
      } catch (const std::exception &sync_error) {
        LOGE("MIGraphX failure synchronization: %s", sync_error.what());
      }
      return {};
    }
  }

  float      *VideoInput() override { return host_video_; }
  int         NumWaypoints() const override { return contract_.waypoints; }
  int         NumViews() const override { return contract_.views; }
  std::size_t VideoNumel() const override { return contract_.video.elements(); }
  int         StatusDim() const override { return contract_.status_dim; }
  int         NumRoutePoints() const override { return (StatusDim() - kStatusMotionDim) / 2; }

 private:
  migraphx::program            program_;
  bool                         loaded_     = false;
  bool                         device_io_  = false;
  float                       *host_video_ = nullptr, *host_status_ = nullptr, *host_plan_ = nullptr;
  void                        *device_video_ = nullptr, *device_status_ = nullptr, *device_plan_ = nullptr;
  hipStream_t                  stream_ = nullptr;
  migraphx_support::Contract   contract_;
  std::vector<float>           video_, status_;
  migraphx::program_parameters inputs_;
};

std::shared_ptr<Planner> CreatePlanner(const std::string &path) {
  try {
    auto planner = std::make_shared<MigraphxPlanner>();
    planner->Init(path);
    return planner;
  } catch (const std::exception &error) {
    LOGE("Cannot load MIGraphX artifact %s: %s", path.c_str(), error.what());
    return nullptr;
  }
}

}  // namespace model::planner
