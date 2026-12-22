#pragma once

#include "Common/Constants.h"
#include "Reconstruction/Operators.h"

namespace libcbct::detail {

// The execution adapter schedules ranges. Angles and normalization always
// refer to the complete acquisition, including for the final partial range.
inline void executeFdk(ConstVolumeView projections, std::size_t first, std::size_t end, ProjectionView padded,
                       ProjectionView filtered, VolumeView volume, const WeightAndPad &weight,
                       ProjectionFilter &filter, const FdkBackprojection &backprojection) {
    const auto count = projections.shape()[2];
    for (std::size_t i = first; i < end; ++i) {
        weight.apply(projections.slice(i), padded);
        filter.apply(padded, filtered);
        // Keep the angle in (-pi, pi] before rounding once for the shader.
        const double view = i <= count / 2 ? static_cast<double>(i) : -static_cast<double>(count - i);
        const float theta = static_cast<float>(static_cast<double>(kTwoPi) * view / count);
        const float scale = static_cast<float>(kPi) / count;
        backprojection.accumulate(filtered, volume, theta, scale);
    }
}

}  // namespace libcbct::detail
