add_library(wgkernel_cuda_kv_cache STATIC
    src/kv_cache.cu
)

target_link_libraries(wgkernel_cuda_kv_cache
    PUBLIC
        wgkernel_cuda_common
)

target_include_directories(wgkernel_cuda_kv_cache
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

wgkernel_configure_target(wgkernel_cuda_kv_cache)
