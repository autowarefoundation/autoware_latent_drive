include_guard(GLOBAL)
get_filename_component(LATENTDRIVE_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
# Embed the same model registry consumed by the Python preparation command.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${LATENTDRIVE_ROOT}/config/model_preparation.json")
file(READ "${LATENTDRIVE_ROOT}/config/model_preparation.json" LATENTDRIVE_MODEL_PREPARATION_DATA)
configure_file("${LATENTDRIVE_ROOT}/cmake/model_preparation_data.hpp.in"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/model_preparation_data.hpp" @ONLY)
set(LATENTDRIVE_BACKEND "TENSORRT" CACHE STRING "Inference backend: TENSORRT or MIGRAPHX")
set_property(CACHE LATENTDRIVE_BACKEND PROPERTY STRINGS TENSORRT MIGRAPHX)
if(NOT LATENTDRIVE_BACKEND MATCHES "^(TENSORRT|MIGRAPHX)$")
  message(FATAL_ERROR "LATENTDRIVE_BACKEND must be TENSORRT or MIGRAPHX")
endif()

function(latentdrive_add_cpu_library target)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)
  find_package(Threads REQUIRED)
  add_library(${target} STATIC
    "${LATENTDRIVE_ROOT}/src/cpp/common/logger.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/common/timer.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/latentdrive/frame_window.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/latentdrive/status_builder.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/visualizer/bev_visualizer.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/visualizer/signal_strip.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/visualizer/route_map.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/visualizer/camera_projector.cpp"
    "${LATENTDRIVE_ROOT}/src/cpp/visualizer/trajectory_smoother.cpp")
  target_include_directories(${target} PUBLIC
    "${LATENTDRIVE_ROOT}/include/common" "${LATENTDRIVE_ROOT}/include/latentdrive"
    "${LATENTDRIVE_ROOT}/include/visualizer" "${LATENTDRIVE_ROOT}/include/utils"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    ${OpenCV_INCLUDE_DIRS})
  target_compile_features(${target} PUBLIC cxx_std_17)
  target_compile_options(${target} PRIVATE -Wall -Wextra)
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(${target} PUBLIC ${OpenCV_LIBS} Threads::Threads)
endfunction()

function(latentdrive_add_inference_library target cpu_target)
  if(LATENTDRIVE_BACKEND STREQUAL "TENSORRT")
    if(NOT CUDA_DIR)
      set(CUDA_DIR "/usr/local/cuda")
    endif()
    if(NOT CUDAToolkit_ROOT)
      set(CUDAToolkit_ROOT "${CUDA_DIR}")
    endif()
    find_package(CUDAToolkit REQUIRED)
    if(NOT TENSORRT_ROOT AND DEFINED ENV{TENSORRT_ROOT})
      set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}")
    endif()
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT} PATH_SUFFIXES include)
    find_library(NVINFER_LIB nvinfer HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib lib64)
    find_library(NVONNXPARSER_LIB nvonnxparser HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib lib64)
    if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT NVONNXPARSER_LIB)
      message(FATAL_ERROR "TensorRT not found (set -DTENSORRT_ROOT=/path/to/TensorRT)")
    endif()
    file(STRINGS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" _major REGEX "define NV_TENSORRT_MAJOR")
    string(REGEX MATCH "[0-9]+" TENSORRT_MAJOR "${_major}")
    if(TENSORRT_MAJOR LESS 10)
      message(FATAL_ERROR "TensorRT >= 10 required; found ${TENSORRT_MAJOR} at ${TENSORRT_INCLUDE_DIR}")
    endif()
    add_library(${target} STATIC
      "${LATENTDRIVE_ROOT}/src/cpp/latentdrive/planner.cpp"
      "${LATENTDRIVE_ROOT}/src/cpp/latentdrive/engine_builder.cpp")
    target_include_directories(${target} BEFORE PRIVATE "${TENSORRT_INCLUDE_DIR}")
    target_link_libraries(${target} PRIVATE ${NVINFER_LIB} ${NVONNXPARSER_LIB} CUDA::cudart)
  else()
    find_package(migraphx 2.19 REQUIRED CONFIG)
    find_package(hip REQUIRED CONFIG)
    find_package(OpenSSL REQUIRED)
    find_package(nlohmann_json REQUIRED)
    add_library(${target} STATIC
      "${LATENTDRIVE_ROOT}/src/cpp/latentdrive/migraphx_planner.cpp"
      "${LATENTDRIVE_ROOT}/src/cpp/latentdrive/migraphx_builder.cpp")
    target_link_libraries(${target} PRIVATE migraphx::c hip::host OpenSSL::Crypto nlohmann_json::nlohmann_json)
    target_compile_definitions(${target} PRIVATE LATENTDRIVE_MIGRAPHX_VERSION="${migraphx_VERSION}")
    target_compile_definitions(${target} PUBLIC LATENTDRIVE_BACKEND_MIGRAPHX=1)
  endif()
  target_compile_options(${target} PRIVATE -Wall -Wextra)
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(${target} PUBLIC ${cpu_target})
endfunction()
