#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "FdkReference.h"
#include "Phantom.h"
#include "Reconstruction/FeldkampCpu.h"
#include "Reconstruction/FeldkampVulkan.h"
#include "Reconstruction/VulkanOperators.h"
#include "Utils/VulkanCompute.h"
#if defined(LIBCBCT_WITH_CUDA)
#include <cuda_runtime.h>
#include "Reconstruction/FeldkampCuda.h"
#endif

namespace libcbct::testing_utils {
namespace {

void checkLoop(const VulkanFdkStatistics &report) {
    if (report.loopTransferBytes || report.loopBufferAllocations || report.loopHostWaits) {
        throw std::runtime_error("Unexpected transfer, buffer allocation or host wait in the FDK loop");
    }
}

template <typename Reconstruct>
void measure(const char *fixture, RampFilter filter, const char *backend, const VolumeF64 &reference,
             Reconstruct reconstruct, VulkanFdkStatistics *report = nullptr) {
    std::array<double, 5> samples{};
    double maximum = 0;
    // Include setup and transfers. Check all runs, but exclude the warm-up from timing.
    for (int run = -1; run < static_cast<int>(samples.size()); ++run) {
        const auto start = std::chrono::steady_clock::now();
        const VolumeF32 output = reconstruct();
        const auto end = std::chrono::steady_clock::now();
        if (report) {
            checkLoop(*report);
        }
        if (run >= 0) {
            samples[run] = std::chrono::duration<double, std::milli>(end - start).count();
        }
        if (output.size<0>() != reference.size<0>() || output.size<1>() != reference.size<1>()
            || output.size<2>() != reference.size<2>()) {
            throw std::runtime_error("FDK output shape mismatch");
        }
        for (std::size_t i = 0; i < output.numel(); ++i) {
            const double difference = std::abs(output.ptr()[i] - reference.ptr()[i]);
            if (!std::isfinite(difference)) {
                throw std::runtime_error("Non-finite FDK result");
            }
            maximum = std::max(maximum, difference);
        }
    }
    std::sort(samples.begin(), samples.end());
    std::fprintf(stderr, "%s,%s,%s,%.3f,%.9g", fixture, filter == RampFilter::RamLak ? "RamLak" : "SheppLogan", backend,
                 samples[samples.size() / 2], maximum);
    if (report) {
        std::cerr << ',' << report->uploadBytes << ',' << report->readbackBytes << ',' << report->bufferAllocations
                  << ',' << report->memory.peakBufferBytes << ',' << report->peakAllocationBytes << ','
                  << report->hostWaits << ',' << report->loopTransferBytes << ',' << report->loopBufferAllocations
                  << ',' << report->loopHostWaits << '\n';
    } else {
        std::cerr << ",,,,,,,,,\n";
    }
    if (maximum >= 1e-6) {
        throw std::runtime_error("FDK maximum absolute error exceeds the reference tolerance");
    }
}

void compare(const char *fixture, const VolumeF32 &input, const Geometry &geometry, VulkanExecutionSession &shared) {
    for (auto filter : { RampFilter::RamLak, RampFilter::SheppLogan }) {
        const auto reference = fdk_reference::reconstruct(input, geometry, filter);
        const auto legacy = [&](const char *backend, const ReconstructionBase &fdk) {
            measure(fixture, filter, backend, reference, [&] { return fdk.reconstruct(input, geometry); });
        };
        legacy("CPU", FeldkampCpu(filter));
        legacy("Vulkan", FeldkampVulkan(LIBCBCT_SLANG_KERNEL_DIR, filter));
#if defined(LIBCBCT_WITH_CUDA)
        int count = 0;
        if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
            legacy("CUDA", FeldkampCuda(filter));
        }
#endif
        VulkanFdkStatistics report{};
        measure(
            fixture, filter, "VulkanRecipe", reference,
            [&] {
                VulkanExecutionSession session(LIBCBCT_SLANG_KERNEL_DIR);
                return session.reconstructFdk(input, geometry, filter, &report);
            },
            &report);
        measure(
            fixture, filter, "VulkanRecipeSameDevice", reference,
            [&] { return shared.reconstructFdk(input, geometry, filter, &report); }, &report);
    }
}

void printDevice() {
    const auto device = VulkanComputeContext().deviceInfo();
    std::cout << "device=" << device.index << " name=" << device.name << "\napiVersion=" << device.apiVersion
              << " driverVersion=" << device.driverVersion << " deviceLocalHeapBytes=" << device.deviceLocalHeapBytes
              << "\nshaderStorageBufferArrayDynamicIndexing=" << device.storageBufferArrayDynamicIndexing
              << " shaderInt64=" << device.shaderInt64 << " bufferFloat32AtomicAdd=" << device.bufferFloat32AtomicAdd
              << "\nmaxStorageDescriptors=" << device.maxStorageDescriptors
              << " maxStorageBufferRange=" << device.maxStorageBufferBytes
              << " maxMemoryAllocationSize=" << device.maxAllocationBytes
              << " minStorageBufferOffsetAlignment=" << device.storageOffsetAlignment
              << "\nmaxComputeWorkGroupCount=" << device.maxWorkGroupCount[0] << ',' << device.maxWorkGroupCount[1]
              << ',' << device.maxWorkGroupCount[2] << " maxComputeWorkGroupSize=" << device.maxWorkGroupSize[0] << ','
              << device.maxWorkGroupSize[1] << ',' << device.maxWorkGroupSize[2]
              << " maxComputeWorkGroupInvocations=" << device.maxWorkGroupInvocations << std::endl;
    VulkanExecutionSession session(LIBCBCT_SLANG_KERNEL_DIR, device.index);
    std::cout << "FDK session created\n";
}

// Keep this opt-in. The host result alone needs 4 GiB or more.
void largeVolume(VulkanExecutionSession &session, int depth, bool estimateOnly) {
    constexpr int width = 1024;
    constexpr int views = 2;
    Geometry geometry(vec2i(8, 8), vec2f(1, 2), vec3i(width, width, depth), 100, 400);
    const auto memory = session.estimateFdkMemory(geometry, views);
    const auto hostOutput = sizeof(float) * width * width * depth;
    std::cout << "depth=" << depth << " blocks=" << memory.volumeBlocks << " slicesPerBlock=" << memory.slicesPerBlock
              << " sinogram=" << memory.sinogramBytes << " volume=" << memory.volumeBytes
              << " workspace=" << memory.workspaceBytes << " staging=" << memory.stagingBytes
              << " peakBufferBytes=" << memory.peakBufferBytes << " hostInput=" << sizeof(float) * 8 * 8 * views
              << " hostOutput=" << hostOutput << " hostReference=" << sizeof(double) * width * 2 * depth << std::endl;
    if (estimateOnly) {
        return;
    }

    // The vertical ramp makes neighboring slices distinguishable at every block boundary.
    VolumeF32 input(8, 8, views);
    for (int p = 0; p < views; ++p) {
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                input(x, y, p) = 0.01f * (1 + y + 2 * p);
            }
        }
    }
    VulkanFdkStatistics report{};
    const auto output = session.reconstructFdk(input, geometry, RampFilter::RamLak, &report);
    checkLoop(report);
    if (output.elements().size_bytes() != hostOutput || report.readbackBytes != memory.volumeBytes
        || report.peakAllocationBytes < memory.peakBufferBytes) {
        throw std::runtime_error("Large volume size or allocation accounting mismatch");
    }
    for (float value : output.elements()) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Non-finite large volume");
        }
    }
    // FDK voxel spacing depends on X. Keeping the middle two Y rows of an
    // even volume preserves their world coordinates with a small FP64 reference.
    geometry.volSize.y = 2;
    const auto expected = fdk_reference::reconstruct(input, geometry, RampFilter::RamLak);
    double maximum = 0;
    for (int z = 0; z < depth; ++z) {
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto difference = std::abs(output(x, width / 2 - 1 + y, z) - expected(x, y, z));
                if (!std::isfinite(difference) || difference >= 1e-6) {
                    throw std::runtime_error("Large volume reference mismatch at x=" + std::to_string(x)
                                             + " y=" + std::to_string(width / 2 - 1 + y) + " z=" + std::to_string(z));
                }
                maximum = std::max(maximum, difference);
            }
        }
        if (z && z % memory.slicesPerBlock == 0) {
            std::cout << "boundary=" << z << " before=" << output(width / 2, width / 2, z - 1)
                      << " after=" << output(width / 2, width / 2, z) << '\n';
        }
    }
    std::cout << "PASS depth=" << depth << " finite=" << output.numel() << " compared=" << expected.numel()
              << " maxAbsError=" << maximum << " uploadBytes=" << report.uploadBytes
              << " readbackBytes=" << report.readbackBytes << " buffers=" << report.bufferAllocations
              << " peakAllocationBytes=" << report.peakAllocationBytes << " hostWaits=" << report.hostWaits
              << std::endl;
}

}  // namespace
}  // namespace libcbct::testing_utils

int main(int argc, char **argv) try {
    using namespace libcbct::testing_utils;
    if (argc == 2) {
        const std::string_view mode(argv[1]);
        if (mode == "--device") {
            printDevice();
            return 0;
        }
        if (mode == "--large" || mode == "--estimate") {
            libcbct::VulkanExecutionSession session(LIBCBCT_SLANG_KERNEL_DIR);
            for (int depth : { 1024, 1025 }) {
                largeVolume(session, depth, mode == "--estimate");
            }
            return 0;
        }
    }
    if (argc != 1) {
        std::cerr << "Usage: cbct_fdk_gpu_benchmark [--device|--estimate|--large]\n";
        return 2;
    }
    const PhantomSetup setup;
    std::cerr << "fixture,filter,backend,median_ms,max_abs_error,upload_bytes,readback_bytes,buffers,peak_buffer_bytes,"
                 "peak_vma_bytes,host_waits,loop_transfer_bytes,loop_buffers,loop_host_waits\n";
    // Keep the same-device case alive across all fixtures. This also keeps the
    // ICD loaded when a timed call destroys its own Vulkan instance.
    libcbct::VulkanExecutionSession shared(LIBCBCT_SLANG_KERNEL_DIR);
    compare("sphere", makeSphereSinogram(setup, kFdkSpheres), setup.geometry(), shared);
    compare("rectangular", rectangularFdkInput(), rectangularFdkGeometry(), shared);
    return 0;
} catch (const libcbct::VulkanUnavailable &error) {
    std::cerr << "SKIP " << error.what() << '\n';
    return 77;
} catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
}
