add_library(wgkernel_cuda_sampling STATIC
    src/sampling.cu
)

target_link_libraries(wgkernel_cuda_sampling
    PUBLIC
        wgkernel_cuda_common
)

target_include_directories(wgkernel_cuda_sampling
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

wgkernel_configure_target(wgkernel_cuda_sampling)
