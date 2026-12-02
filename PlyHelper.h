#pragma once

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>

#include <cuda_runtime.h>

// Writes the points with w > 0 as an ASCII PLY file.
// `rgb` holds 3 bytes (red, green, blue) per point, in the same order as `points`
inline void savePLY(
    const char *filename,
    std::span<const float4> points,
    std::span<const uint8_t> rgb) {
    // Count valid vertices
    size_t count = 0;
    for (const auto &p: points) {
        if (p.w > 0) count++;
    }

    std::ofstream file(filename);
    if (!file) {
        std::cerr << "Failed to open " << filename << " for writing" << std::endl;
        std::exit(1);
    }

    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "element vertex " << count << "\n";
    file << "property float x\n";
    file << "property float y\n";
    file << "property float z\n";
    file << "property uchar red\n";
    file << "property uchar green\n";
    file << "property uchar blue\n";
    file << "end_header\n";

    for (size_t i = 0; i < points.size(); i++) {
        const auto &p = points[i];
        if (!(p.w > 0)) {
            continue;
        }

        // Color from the left (reference) image
        const int r = rgb[3 * i + 0];
        const int g = rgb[3 * i + 1];
        const int b = rgb[3 * i + 2];

        file << p.x << " " << p.y << " " << p.z << " "
                << r << " " << g << " " << b << "\n";
    }
}
