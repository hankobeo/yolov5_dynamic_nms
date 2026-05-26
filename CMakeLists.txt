# CMake lowest version requirement
cmake_minimum_required(VERSION 3.5.1)


# project information
project(detect)


# set ascend path
set(ToolChainRoot "/usr/local/Ascend/nnrt/latest/aarch64-linux") 
set(ToolChainLib ${ToolChainRoot}/lib64)
set(TooChainInclude ${ToolChainRoot}/include)

# set compiler
add_compile_options(-std=c++11)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)


set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  ${CMAKE_SOURCE_DIR}/build)

# 设置编译选项
set(CMAKE_BUILD_TYPE "Debug")  
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
# set(CMAKE_BUILD_TYPE "Release")  
# set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

message(STATUS "Current build type: ${CMAKE_BUILD_TYPE}")

# set ascend path
set(OpencvRoot "/opt/opencv/opencv-3.4.16-new/opencv-3.4.16/install") #   
set(OpencvLib ${OpencvRoot}/lib)
set(OpencvInclude ${OpencvRoot}/include)


# add global include
include_directories(${TooChainInclude} ${OpencvInclude})
link_directories(${ToolChainLib} ${OpencvLib})

# set output path
# set(EXECUTABLE_OUTPUT_PATH ${CMAKE_SOURCE_DIR}/out)
# set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/out)

add_subdirectory("./src")

add_subdirectory("./demo")
