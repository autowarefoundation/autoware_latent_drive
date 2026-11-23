#ifndef __UTILS_HPP__
#define __UTILS_HPP__

#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "logger.hpp"

namespace common {

// @brief: This function is used to read a whole binary file (engine plan,
// calibration cache, ...) into memory. Returns an empty vector on failure
inline std::vector<char> LoadFile(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    LOGE("Failed to open %s", path.c_str());
    return {};
  }
  const std::streamsize size = file.tellg();
  file.seekg(0);
  std::vector<char> data(static_cast<std::size_t>(size));
  if (!file.read(data.data(), size)) {
    LOGE("Short read on %s", path.c_str());
    return {};
  }
  return data;
}

}  // namespace common

#endif  //__UTILS_HPP__
