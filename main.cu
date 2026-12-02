#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "CudaHelpers.h"
#include "StereoHelpers.cuh"
#include "DisparityKernels.cuh"

float run_kernel(const DisparityKernel &kernel, const PixelType *left_d, const PixelType *right_d,
                 const int width, const int height, const int max_disparity, const int radius,
                 float *disparities_d) {
    cudaEvent_t start_event{};
    cudaEvent_t stop_event{};

    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));

    kernel.launch(left_d, right_d, width, height, max_disparity, radius, disparities_d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start_event));
    kernel.launch(left_d, right_d, width, height, max_disparity, radius, disparities_d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop_event));

    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));

    CUDA_CHECK(cudaEventDestroy(stop_event));
    CUDA_CHECK(cudaEventDestroy(start_event));

    return elapsed_ms;
}

void compute_disparities(const Options &options, const Calibration &calib, const PixelType *left_d,
                         const PixelType *right_d, const int width, const int height, float *disparities_d) {
    std::vector<DisparityKernel> kernels;
    for (const auto &kernel: DISPARITY_KERNELS) {
        if ((options.kernel == "all") || options.kernel == kernel.name) {
            kernels.push_back(kernel);
        }
    }

    const int radius = options.window_size / 2;

    for (auto &k: kernels) {
        std::cout << "Running kernel " << k.name << std::endl;
        const float ms = run_kernel(k, left_d, right_d, width, height, calib.ndisp, radius, disparities_d);
        std::cout << "Kernel " << k.name << ": " << ms << " ms" << std::endl;
    }
}

int main(const int argc, char **argv) {
    const Options options = parse_args(argc, argv);
    const Calibration calib = load_calibration(options.calib_path);

    bool known_kernel = options.kernel == "all";
    for (const auto &kernel: DISPARITY_KERNELS) {
        known_kernel = known_kernel || options.kernel == kernel.name;
    }
    if (!known_kernel) {
        std::cerr << "Unknown kernel: " << options.kernel << " (available:";
        for (const auto &[name, _]: DISPARITY_KERNELS) {
            std::cerr << " " << name;
        }
        std::cerr << ", all)" << std::endl;
        std::exit(1);
    }

    int device_count{};
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        std::cerr << "No CUDA devices found" << std::endl;
        std::exit(1);
    }

    constexpr int device_id{0};
    cudaDeviceProp device_prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&device_prop, device_id));
    std::cout << "Num devices: " << device_count << ", using " << device_prop.name
            << " (compute capability " << device_prop.major << "." << device_prop.minor << ")" << std::endl;

    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaFree(nullptr));

    Image image_left{options.image_path_left};
    Image image_right{options.image_path_right};

    const auto width = image_left.width;
    const auto height = image_left.height;

    if (width != image_right.width || height != image_right.height) {
        std::cerr << "Left and right images are not the same dimensions" << std::endl;
        std::exit(1);
    }

    if ((calib.width > 0 && calib.width != width) || (calib.height > 0 && calib.height != height)) {
        std::cerr << "Image dimensions " << width << "x" << height
                << " do not match calibration " << calib.width << "x" << calib.height << std::endl;
        std::exit(1);
    }

    std::cout << "Matching " << width << "x" << height << ", ndisp=" << calib.ndisp
            << ", window " << options.window_size << "x" << options.window_size
            << (options.kernel == "naive" ? " (ignored by naive, which compares single pixels)" : "") << std::endl;

    CUDA_CHECK(image_left.to_device());
    CUDA_CHECK(image_right.to_device());

    const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);

    float *disparities_d{};

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&disparities_d),
        pixel_count * sizeof(*disparities_d)
    ));

    compute_disparities(options, calib, image_left.image_data_device, image_right.image_data_device,
                        width, height, disparities_d);

    const PointCloudRange range = point_cloud_range(options, calib);

    float4 *points_d{};

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&points_d),
        pixel_count * sizeof(*points_d)
    ));

    launch_disparity_to_points(disparities_d, points_d, width, height, calib, range, options.z_scale);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    save_point_cloud(options, points_d, width, height);

    if (options.gt_path) {
        score_disparities(options, disparities_d, width, height);
    }

    CUDA_CHECK(cudaFree(points_d));
    points_d = nullptr;

    CUDA_CHECK(cudaFree(disparities_d));
    disparities_d = nullptr;

    return 0;
}
