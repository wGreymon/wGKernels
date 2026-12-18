add_library(wgkernel_cuda_gemm STATIC
    src/hgemm.cu
    src/sgemm.cu
)

target_link_libraries(wgkernel_cuda_gemm
    PUBLIC
        wgkernel_cuda_common
)

target_include_directories(wgkernel_cuda_gemm
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

wgkernel_configure_target(wgkernel_cuda_gemm)
