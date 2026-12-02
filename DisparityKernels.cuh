#pragma once

#include <climits>

#include <cuda_runtime.h>

#include "CudaHelpers.h"
#include "StereoHelpers.cuh"

__device__ float refine_subpixel(const int best_d, const int best_cost, const int cost_minus, const int cost_plus) {
    float disparity = static_cast<float>(best_d);
    const int curvature = cost_minus - 2 * best_cost + cost_plus;

    if (curvature > 0) {
        disparity += static_cast<float>(cost_minus - cost_plus) / (2.0f * static_cast<float>(curvature));
    }

    return disparity;
}

__global__ void calculate_disparities_naive(const PixelType *image_left,
                                            const PixelType *image_right,
                                            const int width,
                                            const int height,
                                            const int max_disparity,
                                            float *disparities) {
    const int x = static_cast<int>(
        blockIdx.x * blockDim.x + threadIdx.x
    );

    const int y = static_cast<int>(
        blockIdx.y * blockDim.y + threadIdx.y
    );

    if (x >= width || y >= height) {
        return;
    }

    const size_t pixel_index =
        static_cast<size_t>(y) * static_cast<size_t>(width)
        + static_cast<size_t>(x);

    if (max_disparity <= 0) {
        disparities[pixel_index] = INVALID_DISPARITY;
        return;
    }

    const int left_value =
        static_cast<int>(image_left[pixel_index]);

    int best_cost = INT_MAX;
    int best_disparity = 0;

    for (int d = 0; d < max_disparity && (x - d) >= 0; ++d) {

        const size_t right_index =
            pixel_index - static_cast<size_t>(d);

        const int right_value =
            static_cast<int>(image_right[right_index]);

        const int difference = left_value - right_value;

        const int cost =
            (difference < 0) ? -difference : difference;

        if (cost < best_cost) {
            best_cost = cost;
            best_disparity = d;
        }
    }

    disparities[pixel_index] =
        static_cast<float>(best_disparity);
}

__global__ void disparity_to_points(const float *disparities,
                                    float4 *points,
                                    const int width,
                                    const int height,
                                    const Calibration calib,
                                    const float d_min,
                                    const float d_max,
                                    const float z_scale,
                                    const float reference_depth) {
    const int x = static_cast<int>(
        blockIdx.x * blockDim.x + threadIdx.x
    );

    const int y = static_cast<int>(
        blockIdx.y * blockDim.y + threadIdx.y
    );

    if (x >= width || y >= height) {
        return;
    }

    const size_t pixel_index =
        static_cast<size_t>(y) * static_cast<size_t>(width)
        + static_cast<size_t>(x);

    const float d = disparities[pixel_index];
    const float disparity_offset = d + calib.doffs;

    if (d == INVALID_DISPARITY
        || !(d >= d_min && d <= d_max)
        || !(disparity_offset > 0.0f)) {

        points[pixel_index] = make_float4(
            0.0f, 0.0f, 0.0f, 0.0f
        );

        return;
    }

    const float Z =
        calib.fx * calib.baseline / disparity_offset;

    const float X =
        (static_cast<float>(x) - calib.cx) * Z / calib.fx;

    const float Y =
        (calib.cy - static_cast<float>(y)) * Z / calib.fy;

    const float Z_scaled =
        reference_depth + z_scale * (Z - reference_depth);

    points[pixel_index] = make_float4(
        X / 1000.0f,
        Y / 1000.0f,
        -Z_scaled / 1000.0f,
        1.0f
    );
}

__device__ __forceinline__ int windowed_sad_cost(const PixelType *image_left,
                                                  const PixelType *image_right,
                                                  const int width,
                                                  const int x,
                                                  const int y,
                                                  const int disparity,
                                                  const int radius) {
    int cost = 0;

    for (int dy = -radius; dy <= radius; ++dy) {
        const int row = y + dy;
        const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(width);

        for (int dx = -radius; dx <= radius; ++dx) {
            const int left_x = x + dx;
            const int right_x = left_x - disparity;

            const size_t left_index = row_offset + static_cast<size_t>(left_x);
            const size_t right_index = row_offset + static_cast<size_t>(right_x);

            const int left_value = static_cast<int>(image_left[left_index]);
            const int right_value = static_cast<int>(image_right[right_index]);
            const int difference = left_value - right_value;

            cost += (difference < 0) ? -difference : difference;
        }
    }

    return cost;
}

__global__ void calculate_disparities_windowed(const PixelType *image_left, const PixelType *image_right,
                                               const int width, const int height,
                                               const int max_disparity, const int radius,
                                               float *disparities) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    const size_t pixel_index = static_cast<size_t>(y) * static_cast<size_t>(width)
                             + static_cast<size_t>(x);

    if (radius < 0 || x < radius || x >= width - radius
                   || y < radius || y >= height - radius
                   || max_disparity <= 0) {
        disparities[pixel_index] = INVALID_DISPARITY;
        return;
    }

    int last_disparity = max_disparity - 1;
    const int rightmost_search = x - radius;
    if (last_disparity > rightmost_search) {
        last_disparity = rightmost_search;
    }

    if (last_disparity < 0) {
        disparities[pixel_index] = INVALID_DISPARITY;
        return;
    }

    int best_disparity = 0;
    int best_cost = INT_MAX;

    for (int d = 0; d <= last_disparity; ++d) {
        const int cost = windowed_sad_cost(
            image_left, image_right, width, x, y, d, radius
        );

        if (cost < best_cost) {
            best_cost = cost;
            best_disparity = d;
        }
    }

    float refined_disparity = static_cast<float>(best_disparity);

    if (best_disparity > 0 && best_disparity < last_disparity) {
        const int cost_minus = windowed_sad_cost(
            image_left, image_right, width, x, y, best_disparity - 1, radius
        );
        const int cost_plus = windowed_sad_cost(
            image_left, image_right, width, x, y, best_disparity + 1, radius
        );

        refined_disparity = refine_subpixel(
            best_disparity, best_cost, cost_minus, cost_plus
        );
    }

    disparities[pixel_index] = refined_disparity;
}

__device__ __forceinline__ int shared_windowed_sad_cost(const PixelType *left_tile,
                                                        const PixelType *right_tile,
                                                        const int left_tile_width,
                                                        const int right_tile_width,
                                                        const int tx,
                                                        const int ty,
                                                        const int disparity,
                                                        const int radius,
                                                        const int max_disparity) {
    int cost = 0;

    for (int dy = -radius; dy <= radius; ++dy) {
        const int shared_y = ty + radius + dy;

        const size_t left_row_offset =
            static_cast<size_t>(shared_y)
            * static_cast<size_t>(left_tile_width);

        const size_t right_row_offset =
            static_cast<size_t>(shared_y)
            * static_cast<size_t>(right_tile_width);

        for (int dx = -radius; dx <= radius; ++dx) {

            const int left_shared_x = tx + radius + dx;

            const int right_shared_x =
                tx + radius + (max_disparity - 1) - disparity + dx;

            const int left_value = static_cast<int>(
                left_tile[
                    left_row_offset + static_cast<size_t>(left_shared_x)
                ]
            );

            const int right_value = static_cast<int>(
                right_tile[
                    right_row_offset + static_cast<size_t>(right_shared_x)
                ]
            );

            const int difference = left_value - right_value;

            cost += (difference < 0) ? -difference : difference;
        }
    }

    return cost;
}

__global__ void calculate_disparities_shared(const PixelType *image_left,
                                             const PixelType *image_right,
                                             const int width,
                                             const int height,
                                             const int max_disparity,
                                             const int radius,
                                             float *disparities) {
    const int tile_width = static_cast<int>(blockDim.x) + 2 * radius;
    const int tile_height = static_cast<int>(blockDim.y) + 2 * radius;

    const int right_tile_width =
        tile_width + max_disparity - 1;

    const size_t left_tile_elements =
        static_cast<size_t>(tile_width)
        * static_cast<size_t>(tile_height);

    const size_t right_tile_elements =
        static_cast<size_t>(right_tile_width)
        * static_cast<size_t>(tile_height);

    extern __shared__ PixelType shared_tiles[];

    PixelType *left_tile = shared_tiles;
    PixelType *right_tile = shared_tiles  + left_tile_elements;

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);

    const int block_origin_x =
        static_cast<int>(blockIdx.x * blockDim.x);

    const int block_origin_y =
        static_cast<int>(blockIdx.y * blockDim.y);

    const size_t thread_id =
        static_cast<size_t>(ty) * static_cast<size_t>(blockDim.x)
        + static_cast<size_t>(tx);

    const size_t threads_per_block =
        static_cast<size_t>(blockDim.x)
        * static_cast<size_t>(blockDim.y);

    for (size_t index = thread_id;
         index < left_tile_elements;
         index += threads_per_block) {

        const int tile_y =
            static_cast<int>(index / static_cast<size_t>(tile_width));

        const int tile_x =
            static_cast<int>(index % static_cast<size_t>(tile_width));

        const int image_x = block_origin_x - radius + tile_x;
        const int image_y = block_origin_y - radius + tile_y;

        PixelType value = 0;

        if (image_x >= 0 && image_x < width &&
            image_y >= 0 && image_y < height) {

            const size_t image_index =
                static_cast<size_t>(image_y)
                * static_cast<size_t>(width)
                + static_cast<size_t>(image_x);

            value = image_left[image_index];
        }

        left_tile[index] = value;
    }

    const int right_tile_origin_x =
        block_origin_x - radius - (max_disparity - 1);

    for (size_t index = thread_id;
         index < right_tile_elements;
         index += threads_per_block) {

        const int tile_y =
            static_cast<int>(index / static_cast<size_t>(right_tile_width));

        const int tile_x =
            static_cast<int>(index % static_cast<size_t>(right_tile_width));

        const int image_x = right_tile_origin_x + tile_x;
        const int image_y = block_origin_y - radius + tile_y;

        PixelType value = 0;

        if (image_x >= 0 && image_x < width &&
            image_y >= 0 && image_y < height) {

            const size_t image_index =
                static_cast<size_t>(image_y)
                * static_cast<size_t>(width)
                + static_cast<size_t>(image_x);

            value = image_right[image_index];
        }

        right_tile[index] = value;
    }

    __syncthreads();

    const int x = block_origin_x + tx;
    const int y = block_origin_y + ty;

    if (x >= width || y >= height) {
        return;
    }

    const size_t pixel_index =
        static_cast<size_t>(y) * static_cast<size_t>(width)
        + static_cast<size_t>(x);

    if (radius < 0 ||
        x < radius || x >= width - radius ||
        y < radius || y >= height - radius ||
        max_disparity <= 0) {

        disparities[pixel_index] = INVALID_DISPARITY;
        return;
    }

    int last_disparity = max_disparity - 1;

    const int rightmost_search = x - radius;

    if (last_disparity > rightmost_search) {
        last_disparity = rightmost_search;
    }

    if (last_disparity < 0) {
        disparities[pixel_index] = INVALID_DISPARITY;
        return;
    }

    int best_disparity = 0;
    int best_cost = INT_MAX;

    for (int d = 0; d <= last_disparity; ++d) {

        const int cost = shared_windowed_sad_cost(
            left_tile,
            right_tile,
            tile_width,
            right_tile_width,
            tx,
            ty,
            d,
            radius,
            max_disparity
        );

        if (cost < best_cost) {
            best_cost = cost;
            best_disparity = d;
        }
    }

    float refined_disparity =
        static_cast<float>(best_disparity);

    if (best_disparity > 0 &&
        best_disparity < last_disparity) {

        const int cost_minus = shared_windowed_sad_cost(
            left_tile, right_tile,
            tile_width, right_tile_width,
            tx, ty, best_disparity - 1,
            radius, max_disparity
        );

        const int cost_plus = shared_windowed_sad_cost(
            left_tile, right_tile,
            tile_width, right_tile_width,
            tx, ty, best_disparity + 1,
            radius, max_disparity
        );

        refined_disparity = refine_subpixel(
            best_disparity,
            best_cost,
            cost_minus,
            cost_plus
        );
    }

    disparities[pixel_index] = refined_disparity;
}

inline void launch_naive(const PixelType *image_left_d,
                         const PixelType *image_right_d,
                         const int width,
                         const int height,
                         const int max_disparity,
                         [[maybe_unused]] const int radius,
                         float *disparities_d) {

    constexpr int BLOCK_WIDTH = 16;
    constexpr int BLOCK_HEIGHT = 16;

    const dim3 block(BLOCK_WIDTH, BLOCK_HEIGHT);

    const dim3 grid(
        (width + BLOCK_WIDTH - 1) / BLOCK_WIDTH,
        (height + BLOCK_HEIGHT - 1) / BLOCK_HEIGHT
    );

    calculate_disparities_naive<<<grid, block>>>(
        image_left_d,
        image_right_d,
        width,
        height,
        max_disparity,
        disparities_d
    );
}

inline void launch_windowed(const PixelType *image_left_d, const PixelType *image_right_d,
                            const int width, const int height, const int max_disparity, const int radius,
                            float *disparities_d) {
    constexpr int BLOCK_WIDTH = 16;
    constexpr int BLOCK_HEIGHT = 16;

    const dim3 block(BLOCK_WIDTH, BLOCK_HEIGHT);
    const dim3 grid(
        (width + BLOCK_WIDTH - 1) / BLOCK_WIDTH,
        (height + BLOCK_HEIGHT - 1) / BLOCK_HEIGHT
    );

    calculate_disparities_windowed<<<grid, block>>>(
        image_left_d,
        image_right_d,
        width,
        height,
        max_disparity,
        radius,
        disparities_d
    );
}

inline void launch_shared(const PixelType *image_left_d,
                          const PixelType *image_right_d,
                          const int width,
                          const int height,
                          const int max_disparity,
                          const int radius,
                          float *disparities_d) {

    constexpr int BLOCK_WIDTH = 16;
    constexpr int BLOCK_HEIGHT = 16;

    const dim3 block(BLOCK_WIDTH, BLOCK_HEIGHT);

    const dim3 grid(
        (width + BLOCK_WIDTH - 1) / BLOCK_WIDTH,
        (height + BLOCK_HEIGHT - 1) / BLOCK_HEIGHT
    );

    const size_t left_tile_width =
        static_cast<size_t>(BLOCK_WIDTH + 2 * radius);

    const size_t tile_height =
        static_cast<size_t>(BLOCK_HEIGHT + 2 * radius);

    const size_t right_tile_width =
        left_tile_width + static_cast<size_t>(max_disparity - 1);

    const size_t left_tile_elements =
        left_tile_width * tile_height;

    const size_t right_tile_elements =
        right_tile_width * tile_height;

    const size_t shared_bytes =
        (left_tile_elements + right_tile_elements)
        * sizeof(PixelType);

    calculate_disparities_shared<<<grid, block, shared_bytes>>>(
        image_left_d,
        image_right_d,
        width,
        height,
        max_disparity,
        radius,
        disparities_d
    );
}

inline void launch_disparity_to_points(const float *disparities_d,
                                       float4 *points_d,
                                       const int width,
                                       const int height,
                                       const Calibration &calib,
                                       const PointCloudRange &range,
                                       const float z_scale) {

    constexpr int BLOCK_WIDTH = 16;
    constexpr int BLOCK_HEIGHT = 16;

    const dim3 block(BLOCK_WIDTH, BLOCK_HEIGHT);

    const dim3 grid(
        (width + BLOCK_WIDTH - 1) / BLOCK_WIDTH,
        (height + BLOCK_HEIGHT - 1) / BLOCK_HEIGHT
    );

    disparity_to_points<<<grid, block>>>(
        disparities_d,
        points_d,
        width,
        height,
        calib,
        range.d_min,
        range.d_max,
        z_scale,
        range.reference_depth
    );
}

using DisparityLauncher = void (*)(const PixelType *image_left_d, const PixelType *image_right_d,
                                   int width, int height, int max_disparity, int radius, float *disparities_d);

struct DisparityKernel {
    const char *name;
    DisparityLauncher launch;
};

constexpr DisparityKernel DISPARITY_KERNELS[] = {
    {.name = "naive", .launch = launch_naive},
    {.name = "windowed", .launch = launch_windowed},
    {.name = "shared", .launch = launch_shared},
};
