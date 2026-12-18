cmake_minimum_required(VERSION 3.24)
project(wgkernel_python LANGUAGES CXX)

# Build per-device pybind modules against the already-compiled backend libraries.
# This directory is included from the top-level CMakeLists.txt.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED pybind11_DIR)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE _wgkernel_pybind11_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _wgkernel_pybind11_rc
    )
    if(_wgkernel_pybind11_rc EQUAL 0 AND EXISTS "${_wgkernel_pybind11_dir}")
        set(pybind11_DIR "${_wgkernel_pybind11_dir}" CACHE PATH "Path to pybind11 CMake config")
        list(PREPEND CMAKE_PREFIX_PATH "${_wgkernel_pybind11_dir}")
    endif()
endif()
find_package(pybind11 CONFIG REQUIRED)

if(WGKERNEL_ENABLE_CPU)
    pybind11_add_module(wgkernel_cpu
        bindings/cpu_module.cpp
        bindings/cpu/basic_ops.cpp
        bindings/cpu/matrix_ops.cpp
        bindings/cpu/llm_ops.cpp
        bindings/cpu/cv_ext_ops.cpp
    )

    target_link_libraries(wgkernel_cpu PRIVATE
        wgkernel_project_options
        wgkernel_cpu_activation
        wgkernel_cpu_attention
        wgkernel_cpu_convolution
        wgkernel_cpu_elementwise
        wgkernel_cpu_embedding_indexing
        wgkernel_cpu_gemm
        wgkernel_cpu_gemv
        wgkernel_cpu_layout
        wgkernel_cpu_norm
        wgkernel_cpu_pooling
        wgkernel_cpu_reduce
        wgkernel_cpu_rope
    )

    target_include_directories(wgkernel_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/bindings
    )
endif()

# CUDA backend module: wgkernel_cuda.
# Additional device modules should follow the same Python API names so tests can
# load wgkernel_<device> based on --device.
if(WGKERNEL_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(WGKERNEL_CUDA_LIBS
        wgkernel_cuda_reduce
        wgkernel_cuda_activation
        wgkernel_cuda_attention
        wgkernel_cuda_elementwise
        wgkernel_cuda_embedding_indexing
        wgkernel_cuda_gemm
        wgkernel_cuda_gemv
        wgkernel_cuda_layout
        wgkernel_cuda_moe
        wgkernel_cuda_norm
        wgkernel_cuda_convolution
        wgkernel_cuda_pooling
        wgkernel_cuda_quantization
        wgkernel_cuda_fused_ops
        wgkernel_cuda_kv_cache
        wgkernel_cuda_resize
        wgkernel_cuda_rope
        wgkernel_cuda_sampling
    )

    pybind11_add_module(wgkernel_cuda
        bindings/cuda_module.cpp
        bindings/cuda/basic_ops.cpp
        bindings/cuda/matrix_ops.cpp
        bindings/cuda/llm_ops.cpp
        bindings/cuda/cv_ext_ops.cpp
    )

    target_link_libraries(wgkernel_cuda PRIVATE
        wgkernel_project_options
        CUDA::cudart
        ${WGKERNEL_CUDA_LIBS}
    )

    target_include_directories(wgkernel_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/bindings
    )
endif()
