#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "FdkReference.h"
#include "Phantom.h"
#include "SiddonReference.h"

namespace libcbct::testing_utils {
namespace {

TEST(SiddonReference, CentralRayLengthsAndSegmentEndpoints) {
    const Geometry g(vec2i(1, 1), vec2f(6, 6), vec3i(3, 3, 3), 10, 20);
    auto lengths = [](const Geometry &geometry, double angle) {
        std::array<double, 27> weights{};
        visitSiddonWeights(geometry, angle, [&](int, int voxel, double length) { weights[voxel] = length; });
        return weights;
    };
    const auto horizontal = lengths(g, 0);
    const auto diagonal = lengths(g, static_cast<double>(kPi) / 4);
    const Geometry shortRay(vec2i(1, 1), vec2f(12, 12), vec3i(3, 3, 3), 1, 2);
    const auto clipped = lengths(shortRay, 0);
    for (int i = 0; i < 27; ++i) {
        EXPECT_NEAR(horizontal[i], i >= 12 && i <= 14 ? 1.0 : 0.0, 1e-12);
        EXPECT_NEAR(diagonal[i], i == 11 || i == 13 || i == 15 ? std::sqrt(2.0) : 0.0, 1e-12);
        EXPECT_NEAR(clipped[i], i == 13 ? 2.0 : 0.0, 1e-12);
    }
}

class FdkReference : public ::testing::TestWithParam<RampFilter> {};

TEST_P(FdkReference, SphereAttenuationAndFiniteVolume) {
    const PhantomSetup setup;
    const auto input = makeSphereSinogram(setup, kFdkSpheres);
    const auto volume = fdk_reference::reconstruct(input, setup.geometry(), GetParam());
    ASSERT_EQ(volume.numel(), 64u * 64 * 64);
    for (double value : volume.elements()) {
        ASSERT_TRUE(std::isfinite(value));
    }
    EXPECT_NEAR(meanInsideSphere(volume, setup, kFdkSpheres[0]), 0.02, 0.0002);
    EXPECT_NEAR(meanInsideSphere(volume, setup, kFdkSpheres[1]), 0.02, 0.001);
}

TEST_P(FdkReference, IsocenterScaleAndHalfOpenDetectorEdges) {
    const Geometry geometry(vec2i(2, 2), vec2f(1, 2), vec3i(1, 1, 5), 100, 400);
    const double pi = static_cast<double>(kPi);
    const double gain = GetParam() == RampFilter::RamLak ? 1 - 4 / (pi * pi) : 16 / (3 * pi * pi);
    const double factor = pi * gain * 400 / std::sqrt(400 * 400 + 1.25);
    for (int count : { 1, 2, 7 }) {
        VolumeF32 input(2, 2, count);
        for (int p = 0; p < count; ++p) {
            input(0, 0, p) = input(1, 0, p) = 0.02f;
            input(0, 1, p) = input(1, 1, p) = 0.05f;
        }
        const auto volume = fdk_reference::reconstruct(input, geometry, GetParam());
        EXPECT_DOUBLE_EQ(volume(0, 0, 0), 0);
        EXPECT_NEAR(volume(0, 0, 1), (1.5 * 0.02f - 0.5 * 0.05f) * factor, 1e-12);
        EXPECT_NEAR(volume(0, 0, 2), (0.5 * 0.02f + 0.5 * 0.05f) * factor, 1e-12);
        EXPECT_DOUBLE_EQ(volume(0, 0, 3), 0);
        EXPECT_DOUBLE_EQ(volume(0, 0, 4), 0);
    }
}

TEST_P(FdkReference, RectangularDetectorPreservesProjectionSlotsAndInput) {
    const auto geometry = rectangularFdkGeometry();
    const auto input = rectangularFdkInput();
    const auto original = input;
    const auto volume = fdk_reference::reconstruct(input, geometry, GetParam());
    ASSERT_EQ(volume.numel(), 17u * 19 * 5);
    EXPECT_TRUE(std::equal(input.elements().begin(), input.elements().end(), original.elements().begin()));
    VolumeF64 sum(17, 19, 5);
    for (int p = 0; p < 7; ++p) {
        VolumeF32 frame(17, 19, 7);
        std::copy_n(input.ptr() + p * 17 * 19, 17 * 19, frame.ptr() + p * 17 * 19);
        const auto contribution = fdk_reference::reconstruct(frame, geometry, GetParam());
        for (std::size_t i = 0; i < sum.numel(); ++i) {
            sum.ptr()[i] += contribution.ptr()[i];
        }
    }
    for (std::size_t i = 0; i < sum.numel(); ++i) {
        EXPECT_NEAR(sum.ptr()[i], volume.ptr()[i], 1e-12);
    }
}

INSTANTIATE_TEST_SUITE_P(Filters, FdkReference, ::testing::Values(RampFilter::RamLak, RampFilter::SheppLogan));

}  // namespace
}  // namespace libcbct::testing_utils
