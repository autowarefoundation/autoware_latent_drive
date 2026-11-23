#include <chrono>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <utility>

#include "engine_builder.hpp"
#include "migraphx_support.hpp"
#include "model_preparation.hpp"

namespace model::planner {

bool BuildEngine(const BuildParams &params) {
  try {
    if (params.onnx_path.empty() || params.engine_path.empty()) throw std::runtime_error("ONNX and artifact paths required");
    if (params.prec != kFP32 && params.prec != kFP16) throw std::runtime_error("unsupported MIGraphX precision");
    const auto                  model_sha = migraphx_support::Sha256(params.onnx_path);
    nlohmann::json              provenance{{"model_sha256", model_sha}};
    const std::filesystem::path preparation_path(params.onnx_path + ".rewrite.json");
    if (std::filesystem::exists(preparation_path)) {
      std::ifstream sidecar(preparation_path);
      provenance["model_preparation"] = nlohmann::json::parse(sidecar);
      ReferenceModelSha256(provenance);
    }
    const auto architecture = migraphx_support::Architecture();
    // Use the faster routing only with the qualified preparation and device IO.
    // SDK environment options are process-wide.
    const bool fused_routing = architecture == "gfx950" && params.device_io &&
                               provenance.contains("model_preparation") &&
                               provenance.at("model_preparation").at("recipe") == kTailPreparationRecipe;
    const char *matrix_ops = fused_routing
                                 ? "dot,fused_dot,!convolution,!fused_convolution"
                                 : "dot";
    struct DefaultRouting {
      explicit DefaultRouting(bool should_reset) : reset(should_reset) {}
      DefaultRouting(const DefaultRouting &)            = delete;
      DefaultRouting &operator=(const DefaultRouting &) = delete;
      const bool      reset;
      ~DefaultRouting() {
        if (reset) unsetenv("MIGRAPHX_MLIR_USE_SPECIFIC_OPS");
      }
    };
    const DefaultRouting routing{!std::getenv("MIGRAPHX_MLIR_USE_SPECIFIC_OPS")};
    for (const auto &[name, value] : {
             std::pair{"MIGRAPHX_MLIR_USE_SPECIFIC_OPS", matrix_ops},
             std::pair{"MIGRAPHX_GPU_OPTIONS", "{hip_graph:true}"},
             std::pair{"MIGRAPHX_DISABLE_PASSES", "eliminate_common_subexpression,fuse_horizontal"},
             std::pair{"MIGRAPHX_GPU_COMPILE_PARALLEL", "4"}}) {
      if (!std::getenv(name) && setenv(name, value, 0) != 0) {
        throw std::runtime_error(std::string("cannot set MIGraphX compiler default: ") + name);
      }
    }
    const auto             start = std::chrono::steady_clock::now();
    migraphx::onnx_options options;
    options.set_default_dim_value(1);
    auto       program  = migraphx::parse_onnx(params.onnx_path.c_str(), options);
    const auto contract = migraphx_support::Validate(program);
    if (params.prec == kFP16) {
      migraphx::quantize_fp16(program);
      migraphx_support::Validate(program);
    }
    migraphx::compile_options compile;
    compile.set_offload_copy(!params.device_io);
    const bool fast_math = params.prec == kFP16;
    compile.set_fast_math(fast_math);
    compile.set_exhaustive_tune_flag(params.exhaustive_tune);
    program.compile(migraphx::target{"gpu"}, compile);
    migraphx_support::Validate(program, params.device_io);

    const std::filesystem::path artifact(params.engine_path), temporary(params.engine_path + ".tmp");
    migraphx::save(program, temporary.c_str());
    nlohmann::json metadata{{"schema", "latentdrive-migraphx-v1"}, {"backend", "migraphx"}, {"model_sha256", model_sha}, {"artifact_sha256", migraphx_support::Sha256(temporary)}, {"source_onnx", params.onnx_path}, {"architecture", architecture}, {"migraphx_version", LATENTDRIVE_MIGRAPHX_VERSION}, {"hip_runtime_version", migraphx_support::RuntimeVersion()}, {"precision", params.prec == kFP32 ? "fp32" : "fp16"}, {"offload_copy", !params.device_io}, {"fast_math", fast_math}, {"exhaustive_tune", params.exhaustive_tune}, {"video_shape", contract.video.lengths()}, {"status_shape", contract.status.lengths()}, {"plan_shape", contract.plan.lengths()}};
    if (params.device_io) metadata["output_parameter"] = "main:#output_0";
    if (params.prec == kFP16) metadata["quantized_ops"] = {"all"};
    if (provenance.contains("model_preparation")) metadata["model_preparation"] = provenance.at("model_preparation");
    for (const char *name : {"MIGRAPHX_MLIR_USE_SPECIFIC_OPS", "MIGRAPHX_DISABLE_MLIR",
                             "MIGRAPHX_DISABLE_PASSES", "MIGRAPHX_GPU_OPTIONS", "MIGRAPHX_GPU_COMPILE_PARALLEL",
                             "MIGRAPHX_SKIP_BENCHMARKING", "MIGRAPHX_SET_GEMM_PROVIDER",
                             "MIGRAPHX_ENABLE_HIP_GEMM_TUNING", "MIGRAPHX_MLIR_TUNE_EXHAUSTIVE",
                             "MIGRAPHX_MLIR_TUNE_LIMIT"}) {
      if (const char *value = std::getenv(name)) metadata["compile_environment"][name] = value;
    }
    const std::filesystem::path manifest(params.engine_path + ".json"), manifest_tmp(params.engine_path + ".json.tmp");
    std::ofstream               file(manifest_tmp);
    file << metadata.dump(2) << '\n';
    file.close();
    if (!file) throw std::runtime_error("cannot write artifact manifest");
    std::filesystem::rename(temporary, artifact);
    std::filesystem::rename(manifest_tmp, manifest);
    LOG("MIGraphX artifact built in %.1f s -> %s (%s)",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
        params.engine_path.c_str(), architecture.c_str());
    return true;
  } catch (const std::exception &error) {
    LOGE("MIGraphX build failed: %s", error.what());
    return false;
  }
}

Precision GetPrecision(const std::string &precision) {
  if (precision == "fp32") return kFP32;
  if (precision != "fp16") LOGW("Unknown precision '%s'; using fp16", precision.c_str());
  return kFP16;
}

}  // namespace model::planner
