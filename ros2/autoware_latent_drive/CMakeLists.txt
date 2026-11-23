cmake_minimum_required(VERSION 3.22)
project(autoware_latent_drive LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio)

# ============================================================================
# LatentDrive core (the inference/visualizer library, from the parent repo)
# ============================================================================
# Share source selection and backend dependencies with the offline build.
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/LatentDrive.cmake")
latentdrive_add_cpu_library(latentdrive_cpu)
latentdrive_add_inference_library(latentdrive_core latentdrive_cpu)

# ============================================================================
# ROS 2 node
# ============================================================================
find_package(Threads REQUIRED)
add_executable(latentdrive_node src/latentdrive_node.cpp)
target_link_libraries(latentdrive_node latentdrive_core ${OpenCV_LIBS} Threads::Threads)
ament_target_dependencies(latentdrive_node rclcpp sensor_msgs nav_msgs geometry_msgs tf2_ros)

install(TARGETS latentdrive_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/publish_tf_static.py DESTINATION lib/${PROJECT_NAME})

ament_package()
