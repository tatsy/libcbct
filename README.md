# LibCBCT

[![Build](https://github.com/tatsy/libcbct/actions/workflows/build.yaml/badge.svg)](https://github.com/tatsy/libcbct/actions/workflows/build.yaml)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

LibCBCT reconstructs cone-beam CT volumes with the Feldkamp–Davis–Kress (FDK)
algorithm. The C++ API also provides a Siddon forward projector and its adjoint.
The library and CLI run on one Vulkan device per reconstruction.
An independent FP64 CPU implementation supplies reference results for tests.

## Build and test

Use CMake 3.24+, a C++20 compiler with `std::format`, Vulkan headers including
Vulkan-Hpp, a Vulkan loader and the Slang compiler (`slangc`). Set
`VULKAN_SDK` or pass `-DSLANGC_EXECUTABLE=/path/to/slangc` if needed.
CMake fetches VMA, nlohmann/json and cxxopts and builds OpenCV if no local
OpenCV package is found. Tests also fetch GoogleTest. No Git submodules are
required. To use local source trees for the header-only dependencies, set
`FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON` and `FETCHCONTENT_SOURCE_DIR_CXXOPTS`.

```sh
git clone https://github.com/tatsy/libcbct.git
cd libcbct
cmake -S . -B build/vulkan -DCMAKE_BUILD_TYPE=Release -DLIBCBCT_BUILD_TESTS=ON
cmake --build build/vulkan --config Release --parallel
ctest --test-dir build/vulkan -C Release --output-on-failure
```

GPU tests can skip when no compatible device is available. To run just the
[independent reference tests](tests/README.md) without Vulkan, Slang or OpenCV, use a separate build directory.

```sh
cmake -S . -B build/reference -DCMAKE_BUILD_TYPE=Release -DLIBCBCT_REFERENCE_ONLY=ON
cmake --build build/reference --config Release --parallel
ctest --test-dir build/reference -C Release --output-on-failure
```

### VS Code and CMake presets

Select a configure preset in CMake Tools and use its matching build and test
presets. Windows uses Visual Studio x64. macOS uses Ninja.

| Configure preset | Build presets | Test presets |
| --- | --- | --- |
| `msvc2026` | `Debug`, `Release`, `RelWithDebInfo`, `MinSizeRel` | `Debug`, `Release` |
| `msvc2022` | Use the build directory below | Use the build directory below |
| `macos-debug`, `macos-release` | Same as the configure preset | Same as the configure preset |

On Windows with Visual Studio 2022, specify the build directory explicitly.

```sh
cmake --preset msvc2022
cmake --build build/msvc2022 --config Release
ctest --test-dir build/msvc2022 -C Release --output-on-failure
```

On macOS, use the same preset for all three commands.

```sh
cmake --preset macos-release
cmake --build --preset macos-release
ctest --preset macos-release
```

See [macOS verification](docs/benchmarks/vulkan-fdk-operators.md#macos)
for separate KosmicKrisp and MoltenVK runs.

For macOS with Homebrew GCC, use `LIBCBCT_BUILD_OPENCV_FROM_SOURCE=ON`
to build OpenCV with the same C++ standard library. This build omits OpenCV's
`CGImage`/`NSImage` conversion bridges, whose Apple SDK headers require Clang;
libcbct's image file I/O remains available. OpenCV's Cocoa GUI backend also
requires Clang, so use Apple Clang for the example application's volume viewer.

Machine-specific dependency paths belong in the Git-ignored
`CMakeUserPresets.json`. For example, adapt these OpenCV paths for a local
Windows build. `OpenCV_DIR` must contain `OpenCVConfig.cmake`:

```json
{
  "version": 5,
  "configurePresets": [
    {
      "name": "local-msvc2022",
      "inherits": "msvc2022",
      "cacheVariables": {
        "OpenCV_DIR": "C:/path/to/opencv/cmake"
      },
      "environment": {
        "PATH": "C:/path/to/opencv/bin;$penv{PATH}"
      }
    }
  ],
  "buildPresets": [
    {
      "name": "local-release",
      "inherits": "Release",
      "configurePreset": "local-msvc2022"
    }
  ],
  "testPresets": [
    {
      "name": "local-release",
      "inherits": "Release",
      "configurePreset": "local-msvc2022"
    }
  ]
}
```

The Windows F5 launch configuration obtains the executable path from CMake Tools.
Select `cbct_exe` as the launch target and a matching build preset before launching.
F5 prompts for the input `config.json` path.
See the [CMake Tools preset guide](https://github.com/microsoft/vscode-cmake-tools/blob/main/docs/cmake-presets.md)
for the extension's configure, build, and test commands.

### C++ API

Library-owned C++ types, functions, and constants are defined in `libcbct`:

```cpp
#include <libcbct.h>

namespace cbct = libcbct;

cbct::VolumeF32 reconstruct(const cbct::VolumeF32 &sinogram, const cbct::Geometry &geometry) {
    cbct::FeldkampOptions options;
    options.filter = cbct::RampFilter::SheppLogan;
    options.deviceIndex = -1;
    // Set options.kernelDirectory when relocating the generated shaders.
    const cbct::Feldkamp fdk(options);
    return fdk.reconstruct(sinogram, geometry);
}
```

Namespace aliases are optional and belong in consumer code. Public headers do not
introduce global aliases for the former unqualified names. Update existing callers
to use qualified names (or local using declarations) and rebuild downstream C++
binaries, since moving public types and functions changes their ABI.
Logging and assertion APIs are ordinary namespaced C++ functions, including
`libcbct::LIBCBCT_INFO` and `libcbct::LIBCBCT_ASSERT`. They keep compile-time
checked `std::format` messages and report the caller's file, line, and function
using `std::source_location`. Assertions abort on failure unless
`LIBCBCT_DISABLE_ASSERT` is defined (as in Release builds). Function arguments
are evaluated even when assertions are disabled; do not put side effects in
assertion arguments. A function cannot stringify its condition, so supply a
descriptive assertion message when useful.

Use the existing `libcbct::kPi`, `kHalfPi`, `kTwoPi`, `kFourPi`, `kOneOverPi`,
`kOneOverTwoPi`, and `kOneOverFourPi` APIs for mathematical constants. Their
implementation uses `<numbers>` while retaining float/double conversions.

### Migration to Vulkan FDK

Start with a fresh build directory and rebuild consumers against `cbct`.
Remove the old CUDA, Vulkan and Slang enable flags. Vulkan is required for
the library. `LIBCBCT_REFERENCE_ONLY` builds only the test executable.

| Previous usage | Current usage |
| --- | --- |
| `Feldkamp(Backend::Cpu, filter)`, `FeldkampCpu`, `FeldkampCuda` | `Feldkamp(filter)` runs on Vulkan. CPU and CUDA execution are no longer available in the product. |
| `FeldkampVulkan(directory, filter, index)` | `Feldkamp(FeldkampOptions{filter, directory, index})` |
| Per-operator backend overrides | Remove the overrides. All three operators share the selected device. |
| `--backend auto`, `cpu` or `cuda` | Omit the switch or use `--backend vulkan`. Other values fail with a diagnostic. |
| `--ptx-dir` | Use `--spirv-dir` with the generated SPIR-V and reflection files. |

`Feldkamp()` selects Shepp-Logan. Pass `RampFilter::RamLak` for Ram-Lak.
Construction opens the Vulkan session. `deviceInfo()` identifies the selected
device. Reuse the instance for subsequent calls. Copies share a session and
serialize calls. Independent instances can run concurrently.
An unavailable device or missing FDK feature raises `VulkanUnavailable`.
There is no automatic CPU fallback.

**Check device memory before migrating large scans.** The previous Vulkan
implementation uploaded one projection at a time. The new path keeps all
projections on the device throughout reconstruction. A 2048 × 2048 detector
with 1,440 FP32 views needs 22.5 GiB for the input alone. A 512³ FP32 output
adds 0.5 GiB before workspace, staging and driver overhead. This scan will
exceed the capacity of a 16 GiB device. Splitting the volume into blocks or
submitting projections in batches does not reduce the resident input size.
Use `VulkanExecutionSession::estimateFdkMemory(geometry, viewCount)` to check
device limits and estimate the buffer footprint. Available memory may be
lower than the total heap size.

### Execution and device requirements

The input contains FP32 line integrals ordered as `[x, y, view]`, with X
contiguous. The output is an unnormalized FP32 volume ordered as `[x, y, z]`.
The recipe weights and zero-pads each projection, filters it with a batched
real FFT, then adds its distance-weighted backprojection to the volume.
Projection order is preserved. FDK computes equivalent angles in `(-π, π]`
in double precision and passes them to the operator as floats. FDK and Siddon
both evaluate sine and cosine in double precision on the host and pass one
FP32 rotation per view to the shader.

FDK requires Vulkan 1.1, 16 × 16 × 1 workgroups, storage buffer array
dynamic indexing and at least 17 storage buffer descriptors per compute
stage and set. It uses 32-bit block-local indices without FP32 atomics.
Each of the 16 volume blocks contains whole slices and is limited to 1 GiB
or the device limit, whichever is smaller. Allocation and dispatch limits
can reduce the supported volume size.

`VulkanExecutionSession::reconstructFdk(sinogram, geometry, filter, &report)`
runs the shared FDK recipe on the session's device. The optional
`VulkanFdkStatistics` report separates transfers, buffer allocations and host
waits inside the projection loop from the totals for the call. All projections
and coefficients are uploaded before the loop. The session submits up to 16
views per batch and keeps at most two batches in flight on the same queue.
Progress advances when each batch's fence signals. It reaches 100% when
backprojection completes, before the final volume readback.
See the [operator validation notes](tests/README.md#independent-reference-and-vulkan-operators)
and [measurements and capacity tests](docs/benchmarks/vulkan-fdk-operators.md).

### Real FFTs

`VulkanFftPlan` transforms batches of FP32 rows of length `N`, a power of
two starting at 2. `r2c(batch, input, spectrum, workspace)` packs even and
odd samples into an `N/2`-point complex FFT. Each spectrum row contains
`N/2 + 1` interleaved real/imaginary pairs from DC through Nyquist.
`c2r(batch, spectrum, output)` uses the real output as its own scratch.
Both transforms are unnormalized, so a round trip yields `N * input`.
FDK includes the factor `1/N` in the uploaded filter coefficients.
Use `VulkanFftPlan(context, {}, length, rows)` to load the kernels from the
library's build directory, or pass an explicit directory when deploying them.

Use `spectrumBytes()` for the compact spectrum and `workspaceBytes()` for
each real buffer and the R2C workspace. These sizes include all rows.
Pass disjoint ranges within each call. The full-spectrum `forward` and
complex `inverse` methods remain available.

### Siddon projection and adjoint

The example computes `Aᵀ A x` over a sequence of angles, reusing one projection
buffer on the device. Individual operators only record commands. In long
loops, call `session.synchronize()` regularly to submit pending work and wait
for completion. This bounds the size of each submission and reduces the risk
of a GPU timeout. The example uses 16 views per batch. Use smaller batches
for expensive views. The final download submits any remaining work.

```cpp
#include <libcbct.h>
#include <span>
#include <vector>

std::vector<float> normalProjection(std::span<const float> input, std::span<const float> angles) {
    namespace cbct = libcbct;
    const cbct::Geometry geometry(cbct::vec2i(128, 96), cbct::vec2f(1, 1),
                                  cbct::vec3i(64, 64, 48), 500, 1000);
    cbct::VulkanExecutionSession session;
    cbct::VulkanSiddonProjector rays(session, geometry);
    auto x = session.allocateVolume({ 64, 64, 48 });
    auto view = session.allocateProjection({ 128, 96 });
    auto result = session.allocateVolume(x.shape());
    session.upload(input, x);
    session.zero(result);
    for (std::size_t i = 0; i < angles.size(); ++i) {
        rays.project(x, view, angles[i]);
        rays.adjointAdd(view, result, angles[i]);
        if ((i + 1) % 16 == 0) {
            session.synchronize();
        }
    }
    std::vector<float> output(input.size());
    session.download(result, output);
    return output;
}
```

Angles are in radians and use the rotation convention of `vox2pix`.
`project` overwrites every detector pixel with the line integral along the
finite segment from the source to the pixel center. Voxels use half-open
intervals with inclusive lower faces. `adjointAdd` adds the transpose using
the same physical path lengths, without FDK weighting or angular scaling.
One dispatch per volume block keeps each index local to its buffer. Use
the same block depth for both volumes when possible to minimize differences
in the order of FP32 additions. The default allocations above do this.
The adjoint uses 32-bit integer atomic compare-and-swap for FP32 additions.
The order of additions can change the last few bits across runs.

FDK remains the only complete reconstruction algorithm in this release.

## Run

```sh
./build/vulkan/bin/cbct_exe -c /path/to/data/config.json --size 512 \
  --filter ram-lak --vulkan-device 0 --no-preview
```

Use `--filter ram-lak` or `--filter shepp-logan` (default). Omitting
`--vulkan-device` selects a device automatically (index `-1`).
The CLI reads 16-bit TIFFs, converts transmission to line integrals,
normalizes the reconstructed volume and writes `output/volume-512x512x512-uint16.raw`
for the example above. Use `--no-preview` on headless systems.

When relocating the binaries, copy all generated `.spv` files and their matching
`.spirv.json` files from `build/vulkan/kernels/Release` together. Set
`--spirv-dir` or `FeldkampOptions::kernelDirectory` to the new directory,
or pass the directory to the `VulkanExecutionSession` constructor.
The default is the build's kernel directory. Slang runs only at build time.

### File structure

```text
/path/to/data/ +- config.json         # Configuration file
               +- projections/        # Folder containing projection images
                 +- proj_0000.tif     # Projection image at angle 0
                 +- proj_0001.tif     # Projection image at angle 1
                 +- ...
               +- output/             # Folder to save reconstructed volume
```

### Example configuration file (JSON format)

```json
{
  "SOD": 99.19738,
  "SDD": 449.75,
  "PixelSizeX": 0.178,
  "PixelSizeY": 0.178,
  "DetWidth": 896,
  "DetHeight": 896,
  "NumberOfProj": 1000,
  "EndpointDuplicate": true,
  "Clockwise": true
}
```

`NumberOfProj` is the effective number of uniformly spaced projections over a full
turn. Filenames are sorted lexicographically, so use zero-padded indices. With
`EndpointDuplicate: false` (the default), exactly `NumberOfProj` TIFF files are
required. If the acquisition includes a final frame at 360 degrees repeating the
first frame, set `EndpointDuplicate: true`: exactly `NumberOfProj + 1` files are
required and the last file is excluded. For example, 180 effective projections
require 180 files without an endpoint or 181 files with an endpoint. Counts are
checked strictly; an extra file is never discarded automatically.

The first file defines the reference angle zero. `Clockwise` describes acquisition
order and defaults to `true`. Clockwise files are reordered as `[0, N-1, ..., 1]`
after dropping the endpoint, preserving the first frame. The `N` frames correspond
to angles `2*pi*i/N` modulo a full turn. If migrating an existing configuration that
previously supplied `NumberOfProj + 1` images, explicitly set
`EndpointDuplicate: true` only when the last frame repeats the starting angle.

## License

[CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/), 2023-2025 (c) Tatsuya Yatagawa
