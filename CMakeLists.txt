cmake_minimum_required(VERSION 3.21)
project(cdna3-kernels LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)

# Find HIP
find_package(hip REQUIRED)

# Compile HIP kernels
add_library(kernels SHARED
    kernels/fused_rms_norm.hip
)

target_link_libraries(kernels PRIVATE hip::device)
set_target_properties(kernels PROPERTIES
    HIP_ARCHITECTURES "gfx942"
)

# Install
install(TARGETS kernels LIBRARY DESTINATION lib)
