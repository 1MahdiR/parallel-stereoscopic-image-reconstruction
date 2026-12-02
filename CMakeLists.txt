cmake_minimum_required(VERSION 3.18)

# On a machine without a GPU (such as the VALAR login node), give the architecture explicitly.
# For example, -DCMAKE_CUDA_ARCHITECTURES=75 for the T4 GPUs on VALAR.
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS} AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif ()

project(stereo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(stereo
        main.cu
        CudaHelpers.h
        DisparityKernels.cuh
        PlyHelper.h
        StereoHelpers.cuh
        stb_image.h)
