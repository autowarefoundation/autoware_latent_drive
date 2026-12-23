#ifndef LATENTDRIVE_CUDA_UTILS_HPP
#define LATENTDRIVE_CUDA_UTILS_HPP

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <memory>

#define CUDA_CHECK(call) __cudaCheck(call, __FILE__, __LINE__)

static void __cudaCheck(cudaError_t err, const char *file, const int line) {
  if (err != cudaSuccess) {
    printf("ERROR: %s:%d, ", file, line);
    printf("code:%s, reason:%s\n", cudaGetErrorName(err), cudaGetErrorString(err));
    exit(1);
  }
}

namespace common {
namespace cuda {

struct Deleter {
  void operator()(void *p) const { CUDA_CHECK(::cudaFree(p)); }
};

struct HostDeleter {
  void operator()(void *p) const { CUDA_CHECK(::cudaFreeHost(p)); }
};

// unique pointer for cuda device memory
template <typename T>
using cuda_unique_ptr = std::unique_ptr<T, Deleter>;

// unique pointer for cuda pinned host memory
template <typename T>
using cuda_host_unique_ptr = std::unique_ptr<T, HostDeleter>;

// unique pointer for TensorRT interface classes (destroy() is deprecated
// since TensorRT 8, plain delete is the supported release path)
template <typename T>
using nv_unique_ptr = std::unique_ptr<T>;

// @brief: This function is used to allocate `size` bytes of device memory
template <typename T>
cuda_unique_ptr<T> MakeDeviceMemory(std::size_t size) {
  void *ptr = nullptr;
  CUDA_CHECK(::cudaMalloc(&ptr, size));
  return cuda_unique_ptr<T>(static_cast<T *>(ptr));
}

// @brief: This function is used to allocate `size` bytes of pinned host memory
template <typename T>
cuda_host_unique_ptr<T> MakeHostMemory(std::size_t size) {
  void *ptr = nullptr;
  CUDA_CHECK(::cudaMallocHost(&ptr, size));
  return cuda_host_unique_ptr<T>(static_cast<T *>(ptr));
}

}  // namespace cuda
}  // namespace common

#endif
