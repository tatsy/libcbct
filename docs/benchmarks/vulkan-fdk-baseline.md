# FDK before the Vulkan operator migration (M1)

Measured on 2026-12-21 using the production code at `64cefc2`, before the M2
descriptor changes. The [benchmark](../../tests/benchmark_fdk_gpu.cpp) uses
the [fixed test inputs](../../tests/Phantom.h) and compares every unnormalized
FP32 voxel to [independent double-precision FDK](../../tests/FdkReference.h).
The reference uses direct spatial convolution and its own projection and
interpolation formulas. Both filters must yield finite output with maximum
absolute error below `1e-6`.

## Reproduction

Use initialized submodules and a local Vulkan SDK with Slang. Configure a Release
build with tests and Vulkan. Enable CUDA to include the CUDA comparison on a
CUDA-capable host.

```sh
cmake -S . -B build/m1 -DCMAKE_BUILD_TYPE=Release -DLIBCBCT_BUILD_TESTS=ON \
  -DLIBCBCT_WITH_VULKAN=ON -DLIBCBCT_WITH_CUDA=ON
cmake --build build/m1 --config Release --target cbct_reference_tests cbct_fdk_gpu_benchmark --parallel
build/m1/bin/cbct_reference_tests
build/m1/bin/cbct_fdk_gpu_benchmark >progress.log 2>measurements.csv
```

The reference test executable links only GoogleTest and uses header-only
data types. It can also be built with both GPU flags off. With multiple Vulkan
drivers, select the intended ICD and check the device name in the log.

## Wall time and accuracy

Linux, GCC 13.3, OpenMP disabled, NVIDIA GeForce RTX 3080 Laptop GPU (16 GiB),
driver 580.196.07, Vulkan SDK 1.4.370.0, CUDA 12.0. Each row uses one warm-up
and five timed calls. Timing covers the complete legacy `reconstruct()` call,
including device and pipeline setup performed there, allocations, transfers,
progress and synchronization. Input generation, reference computation and
comparison are outside the timer. The error is the maximum over all runs.

| Fixture | Filter | Backend | Median ms | Max absolute error |
|---|---|---|---:|---:|
| Sphere | Ram-Lak | CPU | 859.053 | 8.18306e-8 |
| Sphere | Ram-Lak | Vulkan | 499.298 | 1.19446e-7 |
| Sphere | Ram-Lak | CUDA | 8.425 | 7.68360e-8 |
| Sphere | Shepp-Logan | CPU | 859.508 | 6.47728e-8 |
| Sphere | Shepp-Logan | Vulkan | 323.008 | 1.04030e-7 |
| Sphere | Shepp-Logan | CUDA | 8.459 | 6.08146e-8 |
| Rectangular | Ram-Lak | CPU | 0.283 | 3.25077e-7 |
| Rectangular | Ram-Lak | Vulkan | 179.412 | 4.28218e-7 |
| Rectangular | Ram-Lak | CUDA | 2.890 | 3.17627e-7 |
| Rectangular | Shepp-Logan | CPU | 0.286 | 2.58762e-7 |
| Rectangular | Shepp-Logan | Vulkan | 179.760 | 3.54607e-7 |
| Rectangular | Shepp-Logan | CUDA | 2.850 | 2.58762e-7 |

The sphere input is 128 × 128 × 180 with a 64³ output. The rectangular
input is the positive 17 × 19 × 7 GPU fixture with a 17 × 19 × 5 output.
These small cases include Vulkan context creation and a fence wait for every
view. Use the same settings for M5. The times do not isolate shader costs.

## Buffer accounting

The following counts are per reconstruction and identical for both filters.
A separate instrumented run counted successful Vulkan buffer requests and
mapped writes/reads, then queried VMA statistics at readback when all 12 buffers
were live. The CUDA comparison counted the seven explicit device buffers and
the payloads of the host copies. Peak payload includes staging buffers where
allocated. It excludes driver memory, pipeline objects and cuFFT internal
workspace. VMA reserved 100,663,296 bytes in blocks in both cases.

| Fixture | Backend | Upload bytes | Readback bytes | Buffers | Peak live payload bytes | Peak VMA allocation bytes |
|---|---|---:|---:|---:|---:|---:|
| Sphere | Vulkan | 11,863,040 | 1,048,576 | 12 | 3,082,240 | 3,082,240 |
| Sphere | CUDA | 11,862,532 | 1,048,576 | 7 | 1,508,868 | — |
| Rectangular | Vulkan | 10,592 | 6,460 | 12 | 44,212 | 44,240 |
| Rectangular | CUDA | 10,468 | 6,460 | 7 | 20,348 | — |

To reproduce the payload counts from the buffer sizes, let P be bytes per
projection, V bytes per volume, L the padded row length, H detector height and
N the number of views. R is the response size in bytes, 4L for Vulkan and
4(L/2 + 1) for CUDA. Both upload (N + 1)P + R and download V. The peak
payload is 5P + 20LH + 2V + 2R for Vulkan and 3P + 4LH + 2RH + V + R for CUDA.
