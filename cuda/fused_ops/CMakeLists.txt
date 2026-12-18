add_library(wgkernel_cuda_fused_ops STATIC
    src/fused_ops.cu
)

target_link_libraries(wgkernel_cuda_fused_ops
    PUBLIC
        wgkernel_cuda_common
)

target_include_directories(wgkernel_cuda_fused_ops
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

wgkernel_configure_target(wgkernel_cuda_fused_ops)
