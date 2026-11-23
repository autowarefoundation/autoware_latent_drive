#ifndef LATENTDRIVE_MIGRAPHX_SUPPORT_HPP
#define LATENTDRIVE_MIGRAPHX_SUPPORT_HPP

#include <hip/hip_runtime.h>
#include <openssl/evp.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <migraphx/migraphx.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "logger.hpp"
#include "planner_params.hpp"

namespace model::planner::migraphx_support {

inline void HipCheck(hipError_t result, const char *operation) {
  if (result != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(result));
}

inline std::string Architecture() {
  int device = 0;
  HipCheck(hipGetDevice(&device), "hipGetDevice");
  hipDeviceProp_t properties{};
  HipCheck(hipGetDeviceProperties(&properties, device), "hipGetDeviceProperties");
  const std::string name(properties.gcnArchName);
  const std::string architecture = name.substr(0, name.find(':'));
  if (architecture != "gfx950" && architecture != "gfx1201") {
    throw std::runtime_error("AMD backend supports gfx950 and gfx1201 only");
  }
  return architecture;
}

inline int RuntimeVersion() {
  int version = 0;
  HipCheck(hipRuntimeGetVersion(&version), "hipRuntimeGetVersion");
  return version;
}

inline std::string Sha256(const std::filesystem::path &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open " + path.string());
  const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1) {
    throw std::runtime_error("SHA256 initialization failed");
  }
  std::array<char, 1 << 20> buffer{};
  while (stream.read(buffer.data(), buffer.size()) || stream.gcount()) {
    if (EVP_DigestUpdate(context.get(), buffer.data(), stream.gcount()) != 1) {
      throw std::runtime_error("SHA256 update failed");
    }
  }
  if (!stream.eof()) throw std::runtime_error("read failed: " + path.string());
  std::array<unsigned char, EVP_MAX_MD_SIZE> hash{};
  unsigned int                               size = 0;
  if (EVP_DigestFinal_ex(context.get(), hash.data(), &size) != 1 || size != 32) {
    throw std::runtime_error("SHA256 finalization failed");
  }
  std::ostringstream result;
  result << std::hex << std::setfill('0');
  for (unsigned int i = 0; i < size; ++i) result << std::setw(2) << static_cast<int>(hash[i]);
  return result.str();
}

struct Contract {
  migraphx::shape video, status, plan;
  int             views = 0, status_dim = 0, waypoints = 0;
};

inline Contract Validate(const migraphx::program &program, bool device_io = false) {
  const auto parameters = program.get_parameter_shapes();
  if (parameters.size() != (device_io ? 3 : 2)) throw std::runtime_error("unexpected planner parameters");
  const auto video = parameters[kVideoTensorName], status = parameters[kStatusTensorName];
  const auto outputs = program.get_output_shapes();
  if (outputs.size() != 1) throw std::runtime_error("expected one trajectory output");
  const auto plan = outputs[0];
  if (device_io) {
    const auto buffer = parameters["main:#output_0"];
    if (buffer.type() != plan.type() || buffer.lengths() != plan.lengths() || !buffer.standard()) {
      throw std::runtime_error("invalid device output buffer contract");
    }
  }
  for (const auto &shape : {video, status, plan}) {
    if (shape.type() != migraphx_shape_float_type || !shape.standard()) {
      throw std::runtime_error("expected standard FP32 IO tensors");
    }
  }
  const auto v = video.lengths(), s = status.lengths(), p = plan.lengths();
  if ((v.size() != 5 && v.size() != 6) || v[0] != 1) throw std::runtime_error("invalid video rank/batch");
  const int views = v.size() == 5 ? 1 : static_cast<int>(v[1]);
  if ((views != 1 && views != 3) ||
      std::vector<std::size_t>(v.end() - 4, v.end()) != std::vector<std::size_t>{3, kNumHistFrames, kInputHeight, kInputWidth}) {
    throw std::runtime_error("expected one or three [3,4,256,512] views");
  }
  if (s.size() != 2 || s[0] != 1 || (s[1] != 6 && s[1] != 16)) throw std::runtime_error("invalid status shape");
  if (p.size() != 3 || p[0] != 1 || p[2] != 3 || (p[1] != 8 && p[1] != 40)) {
    throw std::runtime_error("invalid trajectory shape");
  }
  return {video, status, plan, views, static_cast<int>(s[1]), static_cast<int>(p[1])};
}

}  // namespace model::planner::migraphx_support
#endif
