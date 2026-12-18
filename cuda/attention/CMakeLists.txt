add_library(wgkernel_cuda_attention STATIC
    src/standard_attention.cu
    src/flash_attention_like.cu
    src/paged_attention.cu
    src/linear_attention.cu
)

target_link_libraries(wgkernel_cuda_attention
    PUBLIC
        wgkernel_cuda_common
)

target_include_directories(wgkernel_cuda_attention
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

wgkernel_configure_target(wgkernel_cuda_attention)
