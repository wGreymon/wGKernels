add_library(wgkernel_cpu_layout STATIC
    layout.cc
)

target_include_directories(wgkernel_cpu_layout
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

wgkernel_configure_target(wgkernel_cpu_layout)
