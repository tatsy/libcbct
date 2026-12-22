#pragma once

#include <filesystem>
#include <memory>

#include "ReconstructionBase.h"

namespace libcbct {

struct VulkanDeviceInfo;
struct VulkanFdkStatistics;

struct FeldkampOptions {
    RampFilter filter = RampFilter::SheppLogan;
    // Empty selects the SPIR-V directory from the build.
    std::filesystem::path kernelDirectory;
    int deviceIndex = -1;
};

// Each instance owns one Vulkan session. Copies share the session and
// serialize reconstruction calls. Independent instances may run concurrently.
class LIBCBCT_API Feldkamp final : public ReconstructionBase {
public:
    explicit Feldkamp(RampFilter filter = RampFilter::SheppLogan);
    explicit Feldkamp(FeldkampOptions options);

    const VulkanDeviceInfo &deviceInfo() const;
    VolumeF32 reconstruct(const VolumeF32 &sinogram, const Geometry &geometry) const override;
    VolumeF32 reconstruct(const VolumeF32 &sinogram, const Geometry &geometry, VulkanFdkStatistics *report) const;

private:
    struct State;
    std::shared_ptr<State> state_;
};

}  // namespace libcbct
