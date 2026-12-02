#pragma once

#include <cstdio>
#include <cstdlib>

#include <functional>

#include <cuda_runtime.h>

// Exits with an error message if a CUDA call fails, e.g. CUDA_CHECK(cudaMalloc(&buffer, bytes));
#define CUDA_CHECK(cmd)                                                                                                \
    do {                                                                                                               \
        const cudaError_t cuda_check_error_ = cmd;                                                                     \
        if (cuda_check_error_ != cudaSuccess) {                                                                        \
            std::fprintf(stderr, "CUDA error %s:%d '%s'\n", __FILE__, __LINE__,                                        \
                         cudaGetErrorString(cuda_check_error_));                                                       \
            std::exit(EXIT_FAILURE);                                                                                   \
        }                                                                                                              \
    } while (0)

// Prints an error message if a CUDA call fails, and returns its result, e.g. return CUDA_LOG(cudaMalloc(...));
#define CUDA_LOG(cmd)                                                                                                  \
    std::invoke([&]() {                                                                                                \
        const cudaError_t cuda_log_error_ = cmd;                                                                       \
        if (cuda_log_error_ != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA error %s:%d '%s'\n", __FILE__, __LINE__,                                        \
                         cudaGetErrorString(cuda_log_error_));                                                         \
        }                                                                                                              \
        return cuda_log_error_;                                                                                        \
    })
