cmake_minimum_required(VERSION 3.21)

project(streamx LANGUAGES CXX)

# Build settings (latest C++ standard supported by the toolchain; g++ >= 13 required)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# pybind11 + Python (Development.Module ensures proper extension build flags)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# C++ core library (not installed; linked into the Python extension).
# Stage 3+ appends its sources here:
#   src/cpp/StreamXLayers.cpp     (DONE: Tensor, Linear, Conv2d, LayerNorm, LeakyReLU, Softplus, Tanh, Flatten — float64)
#   src/cpp/StreamingOptimizer.cpp  (DONE: StreamingOptimizer, BoundedOptimizer)
#   src/cpp/SparseInit.cpp          (DONE: ERK global-sparsity init)
#   src/cpp/ObsRewardTransforms.cpp (DONE: SampleMeanStd, NormalizeObservation, ScaleReward)
#   src/cpp/StreamQ.cpp / StreamSARSA.cpp / StreamAC.cpp / StreamRAC.cpp ...
#   src/cpp/StreamQ.cpp           (DONE: dense/classic-control Stream-Q agent)
add_library(streamx_cpp STATIC
        src/cpp/Version.cpp
        src/cpp/StreamXLayers.cpp
        src/cpp/StreamingOptimizer.cpp
        src/cpp/SparseInit.cpp
        src/cpp/ObsRewardTransforms.cpp
        src/cpp/StreamQ.cpp
        src/cpp/StreamSARSA.cpp
)
target_include_directories(streamx_cpp PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp
)
target_compile_options(streamx_cpp PRIVATE -O3 -ffp-contract=off)
option(STREAMX_NATIVE "Tune the core for the local CPU" OFF)
if(STREAMX_NATIVE)
    target_compile_options(streamx_cpp PRIVATE -march=native)
endif()

# Python extension module (top-level: import streamx_core)
pybind11_add_module(streamx_core
        src/cpp/pybind.cpp
)

target_link_libraries(streamx_core PRIVATE streamx_cpp)
target_compile_options(streamx_core PRIVATE -ffp-contract=off)

# Let scikit-build-core place the extension correctly inside the wheel
# (use SKBUILD_PLATLIB_DIR instead of Python_SITEARCH)
install(TARGETS streamx_core
        LIBRARY DESTINATION "${SKBUILD_PLATLIB_DIR}"
        ARCHIVE DESTINATION "${SKBUILD_PLATLIB_DIR}"
        RUNTIME DESTINATION "${SKBUILD_PLATLIB_DIR}"
)
