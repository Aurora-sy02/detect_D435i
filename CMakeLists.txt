cmake_minimum_required(VERSION 3.16)

project(realsense2_learning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(realsense2 REQUIRED)
find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})

set(DETECT_2D_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(detect_2d_core STATIC
    src/detection.cpp
    src/options.cpp
    src/pose.cpp
)
target_include_directories(
    detect_2d_core
    PUBLIC
        ${DETECT_2D_INCLUDE_DIR}
        ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(detect_2d_core PUBLIC ${OpenCV_LIBS})

add_executable(detect_6d
    src/app.cpp
    src/detect_2d.cpp
)
target_link_libraries(
    detect_6d
    PRIVATE
        detect_2d_core
        realsense2::realsense2
        ${OpenCV_LIBS}
)

# Compatibility entry point for the existing command name.
add_executable(detect_3d
    src/app.cpp
    src/detect_2d.cpp
)
target_link_libraries(
    detect_3d
    PRIVATE
        detect_2d_core
        realsense2::realsense2
        ${OpenCV_LIBS}
)

add_executable(test1 src/test1.cpp)
target_link_libraries(test1 PRIVATE realsense2::realsense2 ${OpenCV_LIBS})

add_executable(pointcloud src/pointcloud.cpp)
target_include_directories(pointcloud PRIVATE ${realsense2_INCLUDE_DIR})
target_link_libraries(pointcloud PRIVATE realsense2::realsense2 ${OpenCV_LIBS})
