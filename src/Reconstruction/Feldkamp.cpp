#include "Feldkamp.h"

#include <mutex>
#include <utility>

#include "VulkanOperators.h"
#include "detail/FdkValidation.h"

namespace libcbct {

struct Feldkamp::State {
    explicit State(FeldkampOptions options)
        : filter(options.filter)
        , session(std::move(options.kernelDirectory), options.deviceIndex) {
    }

    RampFilter filter;
    VulkanExecutionSession session;
    std::mutex mutex;
};

Feldkamp::Feldkamp(RampFilter filter)
    : Feldkamp(FeldkampOptions{ filter, {}, -1 }) {
}

Feldkamp::Feldkamp(FeldkampOptions options) {
    detail::validateRampFilter(options.filter);
    if (options.kernelDirectory.empty()) {
        options.kernelDirectory = LIBCBCT_SLANG_KERNEL_DIR;
    }
    state_ = std::make_shared<State>(std::move(options));
}

const VulkanDeviceInfo &Feldkamp::deviceInfo() const {
    return state_->session.deviceInfo();
}

VolumeF32 Feldkamp::reconstruct(const VolumeF32 &sinogram, const Geometry &geometry) const {
    return reconstruct(sinogram, geometry, nullptr);
}

VolumeF32 Feldkamp::reconstruct(const VolumeF32 &sinogram, const Geometry &geometry, VulkanFdkStatistics *report) const {
    std::lock_guard lock(state_->mutex);
    return state_->session.reconstructFdk(sinogram, geometry, state_->filter, report);
}

}  // namespace libcbct
