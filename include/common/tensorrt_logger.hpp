#ifndef LATENTDRIVE_TENSORRT_LOGGER_HPP
#define LATENTDRIVE_TENSORRT_LOGGER_HPP

#include <NvInfer.h>

#include "logger.hpp"

namespace logger {

class TensorRTLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char *message) noexcept override {
    Level level = Level::kVERB;
    switch (severity) {
      case Severity::kINTERNAL_ERROR:
      case Severity::kERROR:
        level = Level::kERROR;
        break;
      case Severity::kWARNING:
        level = Level::kWARN;
        break;
      case Severity::kINFO:
        level = Level::kINFO;
        break;
      default:
        break;
    }
    Logger::LogInfo(level, "[TRT] %s", message);
  }
};

}  // namespace logger

#endif
