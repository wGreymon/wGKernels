cmake_minimum_required(VERSION 3.24)

project(wGKernel LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(Warnings)
include(CUDA)
include(Utils)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type" FORCE)
endif()

option(WGKERNEL_ENABLE_CPU "Enable CPU baseline kernels and CPU-specific targets" ON)
option(WGKERNEL_ENABLE_CUDA "Enable CUDA kernels and CUDA-specific targets" ON)
option(WGKERNEL_BUILD_PYTHON "Build Python pybind11 modules" ON)
option(WGKERNEL_BUILD_BENCHMARKS "Build benchmark targets" ON)
option(WGKERNEL_ENABLE_TESTS "Register CTest targets" ON)

add_library(wgkernel_project_options INTERFACE)
wgkernel_enable_warnings(wgkernel_project_options)

if(WGKERNEL_ENABLE_CPU)
    add_subdirectory(cpu)
endif()

if(WGKERNEL_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures to build for")
    endif()
    enable_language(CUDA)
    wgkernel_configure_cuda()
    add_subdirectory(cuda)
endif()

if(WGKERNEL_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    add_subdirectory(python)
endif()

if(WGKERNEL_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(WGKERNEL_ENABLE_TESTS AND WGKERNEL_BUILD_PYTHON)
    include(CTest)
    if(WGKERNEL_ENABLE_CPU)
        add_test(
            NAME wgkernel_cpu_quick
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/run_tests.py"
                    --device cpu --quick --module-dir "$<TARGET_FILE_DIR:wgkernel_cpu>"
        )
    endif()
    if(WGKERNEL_ENABLE_CUDA)
        add_test(
            NAME wgkernel_cuda_quick
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/run_tests.py"
                    --device cuda --quick --module-dir "$<TARGET_FILE_DIR:wgkernel_cuda>"
        )
    endif()
endif()

wgkernel_print_configuration()
