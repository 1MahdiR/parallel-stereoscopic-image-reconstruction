# Stereo Reconstruction in CUDA

A CUDA implementation of stereo block matching that estimates a disparity map from rectified left/right images and converts it into a colored 3D point cloud (`.ply`).

## Implementations

- **Naive:** single-pixel matching using absolute intensity difference.
- **Windowed:** window-based Sum of Absolute Differences (SAD) with sub-pixel refinement.
- **Shared:** windowed SAD using cooperatively loaded shared-memory tiles.
- **3D projection:** converts disparities to camera-space points using the calibration file.

The program also reports kernel execution times using CUDA events and can score disparities against a ground-truth PFM file.

## Requirements

- NVIDIA GPU and compatible NVIDIA driver
- CUDA Toolkit 12 or newer
- C++20 compiler (GCC 10 or newer)
- CMake 3.18 or newer

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
```

Set `CMAKE_CUDA_ARCHITECTURES` to match your GPU (for example, `75` for Tesla T4 or `90` for H100).

## Run

```bash
./build/stereo <left_image> <right_image> <calib.txt> [output.ply] \
    --kernel shared --window 5 --gt <ground_truth.pfm>
```

Available kernels: `naive` (default), `windowed`, `shared`, and `all`.

Options:

- `--window <odd_size>`: matching window size (default: `5`; ignored by `naive`).
- `--z-scale <factor>`: scales output depth for visualization (default: `1`).
- `--gt <file.pfm>`: report coverage and disparity-error metrics.
- `--bad <pixels>`: error threshold for counting a disparity as wrong (default: `2`).
