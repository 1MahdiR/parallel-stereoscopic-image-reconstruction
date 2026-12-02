#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

// https://github.com/nothings/stb/
// The implementation is compiled here, so include this header from exactly one .cu file
#define STB_IMAGE_IMPLEMENTATION
#pragma nv_diag_suppress 550 // "variable was set but never used", inside stb_image
#include "stb_image.h"
#pragma nv_diag_default 550

#include "CudaHelpers.h"
#include "PlyHelper.h"

// Marks pixels with no disparity (e.g. where the matching window does not fit inside the image)
constexpr float INVALID_DISPARITY{-1.0f};

// Pixels are 8-bit grey values
using PixelType = unsigned char;

// ================================================================================================
// Images
// ================================================================================================
struct Image {
    int width{};
    int height{};
    int channels{};
    int channels_in_file{};
    
    PixelType *image_data{};
    PixelType *image_data_device{};

    explicit Image(char const *filename, const int desired_channels = 1) : channels{desired_channels} {
        image_data = stbi_load(filename, &width, &height, &channels_in_file, desired_channels);
        if (!image_data) {
            std::cerr << "Failed to load image: " << filename << " (" << stbi_failure_reason() << ")" << std::endl;
            std::exit(1);
        }
    }

    ~Image() {

        if (image_data) {
            stbi_image_free(image_data);
        }

        if (image_data_device) {
            CUDA_LOG(cudaFree(image_data_device));
            image_data_device = nullptr;
        }
    }

    Image(const Image &other) = delete;

    Image &operator=(const Image &other) = delete;

    cudaError_t to_device() {

        if (image_data == nullptr || size() == 0) {
            return cudaErrorInvalidValue;
        }

        if (image_data_device == nullptr) {

            const cudaError_t alloc_status =
                cudaMalloc(
                    reinterpret_cast<void **>(&image_data_device),
                    size()
                );

            if (alloc_status != cudaSuccess) {
                return alloc_status;
            }
        }

        return cudaMemcpy(
            image_data_device,
            image_data,
            size(),
            cudaMemcpyHostToDevice
        );
    }

    [[nodiscard]] size_t pixels() const {
        return static_cast<size_t>(width) * static_cast<size_t>(height);
    }

    // Size in bytes. stb returns `channels` bytes per pixel, not `channels_in_file`
    [[nodiscard]] size_t size() const {
        return pixels() * static_cast<size_t>(channels);
    }
};

// ================================================================================================
// Calibration (Middlebury calib.txt)
// https://vision.middlebury.edu/stereo/data/scenes2014/
// ================================================================================================
struct Calibration {
    float fx{}; // focal length in pixels (cam0)
    float fy{};
    float cx{}; // principal point of cam0
    float cy{};
    float baseline{}; // mm
    float doffs{}; // x-difference of principal points, cx1 - cx0
    int width{};
    int height{};
    int ndisp{}; // disparity search range is [0, ndisp)
    float vmin{-1.0f}; // optional: tight bounds on the true disparities in the scene, -1 if not given
    float vmax{-1.0f};
};

inline bool parse_camera_matrix(const std::string &value, float (&m)[9]) {
    // Format: [f 0 cx; 0 f cy; 0 0 1]
    std::string cleaned = value;
    std::ranges::replace_if(cleaned, [](const char c) { return c == '[' || c == ']' || c == ';'; }, ' ');

    std::istringstream ss{cleaned};
    for (float &v: m) {
        if (!(ss >> v)) {
            return false;
        }
    }
    return true;
}

inline Calibration load_calibration(const char *filename) {
    std::ifstream file{filename};
    if (!file) {
        std::cerr << "Failed to open calibration file: " << filename << std::endl;
        std::exit(1);
    }

    Calibration calib{};
    bool has_cam0{false}, has_baseline{false}, has_doffs{false}, has_ndisp{false};

    std::string line;
    int line_number{0};
    while (std::getline(file, line)) {
        ++line_number;

        // Tolerate CRLF line endings
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }

        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            std::cerr << "Malformed line " << line_number << " in " << filename << ": " << line << std::endl;
            std::exit(1);
        }

        const std::string key = line.substr(0, eq);
        const std::string value = line.substr(eq + 1);

        try {
            if (key == "cam0") {
                float m[9];
                if (!parse_camera_matrix(value, m)) {
                    std::cerr << "Failed to parse cam0 in " << filename << std::endl;
                    std::exit(1);
                }
                calib.fx = m[0];
                calib.cx = m[2];
                calib.fy = m[4];
                calib.cy = m[5];
                has_cam0 = true;
            } else if (key == "baseline") {
                calib.baseline = std::stof(value);
                has_baseline = true;
            } else if (key == "doffs") {
                calib.doffs = std::stof(value);
                has_doffs = true;
            } else if (key == "ndisp") {
                calib.ndisp = std::stoi(value);
                has_ndisp = true;
            } else if (key == "width") {
                calib.width = std::stoi(value);
            } else if (key == "height") {
                calib.height = std::stoi(value);
            } else if (key == "vmin") {
                calib.vmin = std::stof(value);
            } else if (key == "vmax") {
                calib.vmax = std::stof(value);
            }
            // cam1, isint, dyavg, dymax are not needed
        } catch (const std::exception &) {
            std::cerr << "Failed to parse value for '" << key << "' in " << filename << ": " << value << std::endl;
            std::exit(1);
        }
    }

    if (!has_cam0 || !has_baseline || !has_doffs || !has_ndisp) {
        std::cerr << "Calibration file " << filename << " is missing required keys"
                << " (need cam0, baseline, doffs, ndisp)" << std::endl;
        std::exit(1);
    }

    if (calib.fx <= 0.0f || calib.fy <= 0.0f || calib.baseline <= 0.0f || calib.ndisp <= 0) {
        std::cerr << "Calibration file " << filename << " has invalid values" << std::endl;
        std::exit(1);
    }

    return calib;
}

// ================================================================================================
// Command line
// ================================================================================================

struct Options {
    const char *image_path_left{};
    const char *image_path_right{};
    const char *calib_path{};
    const char *output_path{"output.ply"};
    int window_size{5};
    float z_scale{1.0f};
    const char *gt_path{}; // optional ground truth disparity (.pfm) to score against
    float bad_threshold{2.0f}; // a disparity is wrong if it is off by more than this many pixels
    std::string kernel{"naive"}; // which disparity kernel to run, or "all" to run every kernel
};

inline void print_usage(const char *program) {
    std::cerr << "Usage: " << program
            << " <left_image> <right_image> <calib.txt> [output.ply] [--kernel <name>]"
            << " [--window <size>] [--z-scale <factor>] [--gt <disp.pfm>] [--bad <px>]\n"
            << "  --kernel <name>     disparity kernel: naive (default; single pixels, ignores --window), windowed,\n"
            << "                      shared, or all to run all three.\n"
            << "  --window <size>     matching window is size x size pixels (odd; 1 = single pixel). Default 5, which suits\n"
            << "                      ~700px wide images (MiddEval3 Q). Larger images need larger windows.\n"
            << "  --z-scale <factor>  compress (<1) or exaggerate (>1) depth around the scene centre for\n"
            << "                      viewing; X and Y are unaffected. Default 1 (metric depth).\n"
            << "  --gt <disp.pfm>     score the disparities against a Middlebury ground truth file\n"
            << "                      (disp0.pfm, or disp0GT.pfm for MiddEval3) and report the % wrong.\n"
            << "  --bad <px>          error above which a disparity counts as wrong. Default 2." << std::endl;
}

inline Options parse_args(const int argc, char **argv) {
    Options options{};
    std::vector<const char *> positional;

    // Value following an option, or exit with an error
    const auto option_value = [&](int &i) -> const char * {
        if (i + 1 >= argc) {
            std::cerr << argv[i] << " needs a value" << std::endl;
            print_usage(argv[0]);
            std::exit(1);
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        }

        if (arg == "--window") {
            const char *value = option_value(i);
            char *end{};
            const long size = std::strtol(value, &end, 10);
            if (*end != '\0' || size < 1 || size % 2 == 0) {
                std::cerr << "--window must be an odd positive integer, got: " << value << std::endl;
                std::exit(1);
            }
            options.window_size = static_cast<int>(size);
        } else if (arg == "--z-scale") {
            const char *value = option_value(i);
            char *end{};
            const float scale = std::strtof(value, &end);
            if (*end != '\0' || !(scale > 0.0f)) {
                std::cerr << "--z-scale must be a positive number, got: " << value << std::endl;
                std::exit(1);
            }
            options.z_scale = scale;
        } else if (arg == "--kernel") {
            options.kernel = option_value(i); // checked against the available kernels in main
        } else if (arg == "--gt") {
            options.gt_path = option_value(i);
        } else if (arg == "--bad") {
            const char *value = option_value(i);
            char *end{};
            const float threshold = std::strtof(value, &end);
            if (*end != '\0' || !(threshold > 0.0f)) {
                std::cerr << "--bad must be a positive number, got: " << value << std::endl;
                std::exit(1);
            }
            options.bad_threshold = threshold;
        } else if (arg.starts_with("--")) {
            std::cerr << "Unknown option: " << arg << std::endl;
            print_usage(argv[0]);
            std::exit(1);
        } else {
            positional.push_back(argv[i]);
        }
    }

    if (positional.size() < 3 || positional.size() > 4) {
        print_usage(argv[0]);
        std::exit(1);
    }

    options.image_path_left = positional[0];
    options.image_path_right = positional[1];
    options.calib_path = positional[2];
    if (positional.size() == 4) {
        options.output_path = positional[3];
    }

    return options;
}

// ================================================================================================
// Point cloud
// ================================================================================================

// Disparities that disparity_to_points keeps, and the depth that --z-scale compresses towards
struct PointCloudRange {
    float d_min; // disparities outside [d_min, d_max] are discarded as outliers
    float d_max;
    float reference_depth; // mm, the depth of the middle of the range
};

// The scene's own disparity bounds (vmin/vmax) when the calibration file has them, otherwise everything the
// search could produce
inline PointCloudRange point_cloud_range(const Options &options, const Calibration &calib) {
    const bool has_bounds = calib.vmin >= 0.0f && calib.vmax > calib.vmin;
    const float d_min = has_bounds ? calib.vmin : 0.0f;
    const float d_max = has_bounds ? calib.vmax : static_cast<float>(calib.ndisp - 1);
    const float reference_depth = calib.fx * calib.baseline / (0.5f * (d_min + d_max) + calib.doffs);

    std::cout << "Keeping disparities in [" << d_min << ", " << d_max << "]"
            << (has_bounds ? " (vmin/vmax)" : " (search range)") << ", z-scale " << options.z_scale << std::endl;

    return {d_min, d_max, reference_depth};
}

// Copies the device point cloud (one float4 per pixel of the left image, see disparity_to_points) to the host and
// writes the points with w > 0 as a PLY file, colored from the left image
inline void save_point_cloud(const Options &options, const float4 *points_d, const int width, const int height) {
    const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);

    std::vector<float4> points_h(pixel_count);
    CUDA_CHECK(cudaMemcpy(points_h.data(), points_d, pixel_count * sizeof(float4), cudaMemcpyDeviceToHost));

    // Matching runs on greyscale, but color the point cloud from the RGB left image
    const Image image_left_rgb{options.image_path_left, 3};
    savePLY(options.output_path, points_h, {image_left_rgb.image_data, image_left_rgb.size()});
    std::cout << "Wrote " << options.output_path << std::endl;
}

// ================================================================================================
// Scoring against ground truth
// ================================================================================================

// Reads a greyscale PFM file
// Middlebury uses PFM for ground truth disparities
// Returns the values top row first; unknown disparities are stored as infinity.
inline std::vector<float> load_pfm(const char *filename, int &width, int &height) {
    std::ifstream file{filename, std::ios::binary};
    if (!file) {
        std::cerr << "Failed to open ground truth file: " << filename << std::endl;
        std::exit(1);
    }

    // Header: "Pf\n<width> <height>\n<scale>\n", scale < 0 means little-endian floats
    std::string magic;
    float scale{};
    file >> magic >> width >> height >> scale;
    file.get(); // the single whitespace character before the data
    if (!file || magic != "Pf" || width <= 0 || height <= 0) {
        std::cerr << "Not a greyscale PFM file: " << filename << std::endl;
        std::exit(1);
    }

    const size_t count = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<float> rows_bottom_up(count);
    file.read(reinterpret_cast<char *>(rows_bottom_up.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (static_cast<size_t>(file.gcount()) != count * sizeof(float)) {
        std::cerr << "Ground truth file is truncated: " << filename << std::endl;
        std::exit(1);
    }

    if (scale > 0.0f) {
        // Big-endian data: swap the bytes of every float
        for (float &value: rows_bottom_up) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            bits = (bits >> 24) | ((bits >> 8) & 0xff00u) | ((bits << 8) & 0xff0000u) | (bits << 24);
            std::memcpy(&value, &bits, sizeof(bits));
        }
    }

    // PFM stores the bottom row first
    std::vector<float> values(count);
    for (int y = 0; y < height; ++y) {
        std::copy_n(rows_bottom_up.begin() + static_cast<size_t>(height - 1 - y) * width, width,
                    values.begin() + static_cast<size_t>(y) * width);
    }
    return values;
}

// Compares the device disparity map with the ground truth and prints how many disparities are wrong.
// Only pixels with a known ground truth disparity are scored.
inline void score_disparities(const Options &options, const float *disparities_d, const int width, const int height) {
    int gt_width{}, gt_height{};
    const std::vector<float> gt = load_pfm(options.gt_path, gt_width, gt_height);
    if (gt_width != width || gt_height != height) {
        std::cerr << "Ground truth is " << gt_width << "x" << gt_height << " but the images are "
                << width << "x" << height << std::endl;
        std::exit(1);
    }

    std::vector<float> disparities(gt.size());
    CUDA_CHECK(cudaMemcpy(disparities.data(), disparities_d, disparities.size() * sizeof(float),
        cudaMemcpyDeviceToHost));

    size_t with_gt = 0;
    size_t wrong = 0;
    double error_sum = 0.0;
    std::vector<float> errors;

    for (size_t i = 0; i < gt.size(); ++i) {
        if (!std::isfinite(gt[i])) {
            continue; // unknown ground truth
        }
        ++with_gt;

        if (disparities[i] < 0.0f) {
            continue; // no disparity computed (INVALID_DISPARITY), counted in coverage instead
        }

        const float error = std::fabs(disparities[i] - gt[i]);
        errors.push_back(error);
        error_sum += error;
        if (error > options.bad_threshold) {
            ++wrong;
        }
    }

    if (errors.empty()) {
        std::cout << "Score: no pixels to compare against the ground truth" << std::endl;
        return;
    }

    std::ranges::nth_element(errors, errors.begin() + static_cast<std::ptrdiff_t>(errors.size() / 2));
    const float median = errors[errors.size() / 2];

    const double scored = static_cast<double>(errors.size());
    std::printf("Score vs ground truth (%zu pixels with known disparity):\n", with_gt);
    std::printf("  coverage      %5.1f %%  (pixels that got a disparity)\n",
                100.0 * scored / static_cast<double>(with_gt));
    std::printf("  wrong         %5.1f %%  (off by more than %g px)\n", 100.0 * static_cast<double>(wrong) / scored,
                options.bad_threshold);
    std::printf("  median error  %5.2f px\n", median);
    std::printf("  mean error    %5.2f px\n", error_sum / scored);
}
