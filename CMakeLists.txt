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

# Keep the source order so declarations in each implementation precede users.
pybind11_add_module(streamx_core
        src/cpp/Version.cpp
        src/cpp/StreamXLayers.cpp
        src/cpp/StreamingOptimizer.cpp
        src/cpp/SparseInit.cpp
        src/cpp/ObsRewardTransforms.cpp
        src/cpp/StreamQ.cpp
        src/cpp/StreamSARSA.cpp
        src/cpp/pybind.cpp
)
set_target_properties(streamx_core PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE BATCH UNITY_BUILD_BATCH_SIZE 0)
target_compile_options(streamx_core PRIVATE -O3 -ffp-contract=off)
option(STREAMX_NATIVE "Tune the core for the local CPU" OFF)
if(STREAMX_NATIVE)
    target_compile_options(streamx_core PRIVATE -march=native)
endif()

# Let scikit-build-core place the extension correctly inside the wheel
# (use SKBUILD_PLATLIB_DIR instead of Python_SITEARCH)
install(TARGETS streamx_core
        LIBRARY DESTINATION "${SKBUILD_PLATLIB_DIR}"
        ARCHIVE DESTINATION "${SKBUILD_PLATLIB_DIR}"
        RUNTIME DESTINATION "${SKBUILD_PLATLIB_DIR}"
)

option(STREAMX_TORCH_REFERENCE "Build the CPU float32 Stream-AC, Stream-RAC and Stream-TD backends" OFF)
if(STREAMX_TORCH_REFERENCE)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
                "import pathlib, torch; print(pathlib.Path(torch.__file__).parent, int(torch._C._GLIBCXX_USE_CXX11_ABI), torch._C._PYBIND11_COMPILER_TYPE, torch._C._PYBIND11_STDLIB, torch._C._PYBIND11_BUILD_ABI, sep=';')"
        OUTPUT_VARIABLE torch_config
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    list(GET torch_config 0 torch_dir)
    list(GET torch_config 1 torch_abi)
    list(GET torch_config 2 torch_pybind_compiler)
    list(GET torch_config 3 torch_pybind_stdlib)
    list(GET torch_config 4 torch_pybind_abi)
    Python_add_library(streamx_rac MODULE WITH_SOABI src/cpp/StreamRAC.cpp)
    Python_add_library(streamx_ac MODULE WITH_SOABI src/cpp/StreamAC.cpp)
    Python_add_library(streamx_td MODULE WITH_SOABI src/cpp/StreamTD.cpp)
    foreach(target streamx_rac streamx_ac streamx_td)
        target_compile_options(${target} PRIVATE -ffp-contract=off)
        if(STREAMX_NATIVE)
            target_compile_options(${target} PRIVATE -march=native)
        endif()
        target_include_directories(${target} SYSTEM PRIVATE "${torch_dir}/include")
        target_compile_definitions(${target} PRIVATE
            _GLIBCXX_USE_CXX11_ABI=${torch_abi}
            PYBIND11_COMPILER_TYPE="${torch_pybind_compiler}"
            PYBIND11_STDLIB="${torch_pybind_stdlib}"
            PYBIND11_BUILD_ABI="${torch_pybind_abi}"
        )
        target_link_libraries(${target} PRIVATE
            "${torch_dir}/lib/libtorch_python.so"
            "${torch_dir}/lib/libtorch.so"
            "${torch_dir}/lib/libtorch_cpu.so"
            "${torch_dir}/lib/libc10.so"
        )
        set_target_properties(${target} PROPERTIES INSTALL_RPATH "$ORIGIN/torch/lib")
        install(TARGETS ${target} LIBRARY DESTINATION "${SKBUILD_PLATLIB_DIR}")
    endforeach()
endif()
