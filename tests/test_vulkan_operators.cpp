#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "FdkReference.h"
#include "Phantom.h"
#include "Reconstruction/FilterUtils.h"
#include "Reconstruction/VulkanOperators.h"
#include "SiddonReference.h"
#include "Utils/SlangSpirvKernel.h"

namespace libcbct::tests {
namespace {

namespace reference = testing_utils::fdk_reference;

double maximumError(std::span<const float> actual, std::span<const double> expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error("Reference size mismatch");
    }
    double maximum = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(actual[i] - expected[i]);
        if (!std::isfinite(error)) {
            throw std::runtime_error("Non-finite operator output");
        }
        maximum = std::max(maximum, error);
    }
    return maximum;
}

// Independent direct DFT of each row, including the full padded tail.
std::vector<double> directFilteredRows(std::span<const float> input, int length, double pitch, RampFilter filter) {
    using Complex = std::complex<double>;
    std::vector<double> result(input.size());
    for (int k = 0; k < length; ++k) {
        std::vector<Complex> basis(length);
        Complex response{};
        for (int j = 0; j < length; ++j) {
            basis[j] = std::polar(1.0, -static_cast<double>(kTwoPi) * k * j / length);
            const int offset = j <= length / 2 ? j : j - length;
            response += reference::rampKernel(offset, pitch, filter) * basis[j];
        }
        for (std::size_t base = 0; base < input.size(); base += length) {
            Complex frequency{};
            for (int x = 0; x < length; ++x) {
                frequency += static_cast<double>(input[base + x]) * basis[x];
            }
            for (int x = 0; x < length; ++x) {
                result[base + x] += (frequency * response * std::conj(basis[x])).real() / length;
            }
        }
    }
    return result;
}

class VulkanOperators : public ::testing::Test {
protected:
    std::optional<VulkanExecutionSession> session;
    void SetUp() override {
        try {
            session.emplace(LIBCBCT_SLANG_KERNEL_DIR);
        } catch (const VulkanUnavailable &error) {
            GTEST_SKIP() << error.what();
        }
    }

    void checkRecipe(const VolumeF32 &input, const Geometry &geometry, RampFilter filter, const std::string &name) {
        SCOPED_TRACE(name);
        const auto expected = reference::reconstruct(input, geometry, filter);
        const auto before = session->statistics();
        const auto plan = session->estimateFdkMemory(geometry, input.size<2>());
        EXPECT_EQ(session->statistics().bufferAllocations, before.bufferAllocations);
        VulkanFdkStatistics report{};
        const auto output = session->reconstructFdk(input, geometry, filter, &report);
        ASSERT_EQ(output.size<0>(), expected.size<0>());
        ASSERT_EQ(output.size<1>(), expected.size<1>());
        ASSERT_EQ(output.size<2>(), expected.size<2>());
        const double error = maximumError(output.elements(), expected.elements());
        RecordProperty(name + "_max_error", std::format("{:.9g}", error));
        EXPECT_LT(error, 1e-6);
        EXPECT_EQ(report.loopTransferBytes, 0u);
        EXPECT_EQ(report.loopBufferAllocations, 0u);
        EXPECT_EQ(report.loopHostWaits, (input.size<2>() + 15) / 16);
        EXPECT_EQ(report.memory.peakBufferBytes, plan.peakBufferBytes);
        EXPECT_GE(report.peakAllocationBytes, plan.peakBufferBytes);
        EXPECT_EQ(report.bufferAllocations, session->statistics().bufferAllocations - before.bufferAllocations);
        EXPECT_EQ(report.uploadBytes + report.readbackBytes,
                  session->statistics().transferBytes - before.transferBytes);
        const auto detector = input.size<0>() * input.size<1>();
        const auto length = paddedFFTLength(input.size<0>());
        const auto bins = length / 2 + 1;
        const auto coefficients = detector + bins;
        const auto fftFloats = (2 * length + 2 * bins) * input.size<1>();
        EXPECT_EQ(plan.workspaceBytes, (2 * detector + fftFloats + bins + 1) * sizeof(float));
        EXPECT_EQ(report.uploadBytes, plan.sinogramBytes + coefficients * sizeof(float));
        EXPECT_EQ(report.readbackBytes, plan.volumeBytes);
        // Two coefficient uploads, one or more input uploads before recording
        // the recipe, and a single readback for these one-block fixtures.
        const auto stride = plan.sinogramBytes / input.size<2>();
        EXPECT_EQ(plan.stagingBytes, std::max(stride, plan.volumeBytes));
        const auto viewsPerUpload = plan.stagingBytes / stride;
        EXPECT_EQ(report.hostWaits, report.loopHostWaits + 3u + (input.size<2>() + viewsPerUpload - 1) / viewsPerUpload);
        EXPECT_EQ(report.bufferAllocations, 12u);
    }
};

TEST_F(VulkanOperators, FdkRecipeMatchesEverySphereVoxelForBothFilters) {
    const testing_utils::PhantomSetup setup;
    const auto input = testing_utils::makeSphereSinogram(setup, testing_utils::kFdkSpheres);
    checkRecipe(input, setup.geometry(), RampFilter::RamLak, "sphere_ramlak");
    checkRecipe(input, setup.geometry(), RampFilter::SheppLogan, "sphere_shepp");
}

TEST_F(VulkanOperators, FdkReportsCompletedBatchesAndPreservesGlobalProjectionAngles) {
    const Geometry geometry(vec2i(8, 8), vec2f(1, 1), vec3i(8, 8, 8), 100, 400);
    for (const int views : { 16, 17, 32, 33 }) {
        SCOPED_TRACE(views);
        VolumeF32 input(8, 8, views);
        for (int i = 0; i < views; ++i) {
            input(i % 8, 3, i) = 0.01f * (1 + i % 5);
        }
        VulkanFdkStatistics report{};
        ::testing::internal::CaptureStdout();
        const auto output = session->reconstructFdk(input, geometry, RampFilter::RamLak, &report);
        const auto progress = ::testing::internal::GetCapturedStdout();
        const auto expected = reference::reconstruct(input, geometry, RampFilter::RamLak);
        EXPECT_LT(maximumError(output.elements(), expected.elements()), 1e-6);
        EXPECT_EQ(report.loopTransferBytes, 0u);
        EXPECT_EQ(report.loopBufferAllocations, 0u);
        EXPECT_EQ(report.loopHostWaits, (views + 15) / 16);
        EXPECT_EQ(std::count(progress.begin(), progress.end(), '%'), report.loopHostWaits);
        std::size_t position = 0;
        for (int i = 0; i < views; i += 16) {
            position = progress.find(std::format("| {}/{} [", std::min(i + 16, views), views), position);
            ASSERT_NE(position, std::string::npos) << progress;
        }
    }
}

TEST_F(VulkanOperators, FdkRecipeHandlesNewInputZeroProjectionsAndShapeChanges) {
    auto input = testing_utils::rectangularFdkInput();
    const auto geometry = testing_utils::rectangularFdkGeometry();
    checkRecipe(input, geometry, RampFilter::RamLak, "rectangular_ramlak");
    checkRecipe(input, geometry, RampFilter::SheppLogan, "rectangular_shepp");
    std::fill_n(input.ptr(), input.numel(), 0.0f);
    const auto zero = session->reconstructFdk(input, geometry);
    for (auto value : zero.elements()) {
        ASSERT_EQ(value, 0.0f);
    }
    input(8, 9, 4) = 0.125f;
    checkRecipe(input, geometry, RampFilter::SheppLogan, "changed_input");
    const Geometry other(vec2i(5, 6), vec2f(1, 1), vec3i(3, 4, 5), 100, 400);
    VolumeF32 single(5, 6, 1);
    single(2, 2, 0) = 0.0625f;
    checkRecipe(single, other, RampFilter::RamLak, "changed_shape");
}

TEST_F(VulkanOperators, FdkPreflightRejectsInvalidOrOversizedRequestsBeforeAllocating) {
    const auto before = session->statistics();
    auto geometry = testing_utils::rectangularFdkGeometry();
    const auto input = testing_utils::rectangularFdkInput();
    EXPECT_THROW(session->reconstructFdk(VolumeF32(17, 19, 0), geometry), InvalidArgument);
    EXPECT_THROW(session->reconstructFdk(VolumeF32(19, 17, 7), geometry), InvalidArgument);
    EXPECT_THROW(session->reconstructFdk(input, geometry, static_cast<RampFilter>(-1)), InvalidArgument);
    EXPECT_THROW(session->estimateFdkMemory(geometry, 0), InvalidArgument);
    // Estimate a hypothetical input without allocating device or host storage.
    try {
        (void)session->estimateFdkMemory(testing_utils::PhantomSetup{}.geometry(), std::numeric_limits<int>::max());
        FAIL() << "Expected the hypothetical 128 TiB sinogram to exceed device capacity";
    } catch (const InvalidArgument &error) {
        RecordProperty("capacity_diagnostic", error.what());
        if constexpr (sizeof(std::size_t) >= 8) {
            EXPECT_NE(std::string(error.what()).find("local heaps total"), std::string::npos);
        }
    }
    geometry.volSize = vec3i(1024, 1024, 4097);
    try {
        (void)session->reconstructFdk(input, geometry);
        FAIL() << "A volume over 16 GiB must exceed the fixed descriptor array";
    } catch (const InvalidArgument &error) {
        RecordProperty("descriptor_diagnostic", error.what());
        EXPECT_NE(std::string(error.what()).find("bytes"), std::string::npos);
        EXPECT_NE(std::string(error.what()).find("descriptor array holds 16"), std::string::npos);
    }
    EXPECT_EQ(session->statistics().bufferAllocations, before.bufferAllocations);
    EXPECT_EQ(session->statistics().transferBytes, before.transferBytes);
}

TEST_F(VulkanOperators, PackedTransfersPreserveBitsAcrossAlignedSlicesAndShortLastBlock) {
    constexpr std::size_t pixels = 17 * 19;
    std::vector<float> input(pixels * 5), output(input.size()), slice(pixels);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = std::bit_cast<float>(static_cast<std::uint32_t>(i * 2654435761u));
    }
    for (std::size_t depth : { 5, 2, 1 }) {
        SCOPED_TRACE(depth);
        const auto before = session->statistics();
        auto volume = session->allocateVolume({ 17, 19, 5 }, depth);
        EXPECT_EQ(session->statistics().bufferAllocations - before.bufferAllocations, (5 + depth - 1) / depth);
        EXPECT_EQ(volume.context(), session->context());
        EXPECT_THROW(volume.slice(5), InvalidArgument);
        EXPECT_TRUE(volume.overlaps(volume.slice(2)));
        EXPECT_FALSE(volume.slice(1).overlaps(volume.slice(2)));
        session->upload(input, volume);
        session->download(volume, output);
        EXPECT_EQ(std::memcmp(input.data(), output.data(), input.size() * sizeof(float)), 0);
        for (std::size_t z = 0; z < 5; ++z) {
            session->download(volume.slice(z), slice);
            EXPECT_EQ(std::memcmp(input.data() + z * pixels, slice.data(), pixels * sizeof(float)), 0);
        }
        session->zero(volume);
        session->upload(slice, volume.slice(1));
        session->download(volume, output);
        EXPECT_EQ(std::memcmp(slice.data(), output.data() + pixels, pixels * sizeof(float)), 0);
        for (std::size_t i = 0; i < output.size(); ++i) {
            if (i / pixels != 1) {
                ASSERT_EQ(output[i], 0);
            }
        }
    }
}

TEST_F(VulkanOperators, RejectsInvalidRangesBeforeWritingAndRetainsStorage) {
    const auto before = session->statistics();
    EXPECT_THROW(session->allocateVolume({ 4, 3, 17 }, 1), InvalidArgument);
    EXPECT_THROW(session->allocateVolume({ 0, 1, 2 }), InvalidArgument);
    EXPECT_THROW(session->allocateProjection({ std::numeric_limits<std::size_t>::max(), 2 }), InvalidArgument);
    EXPECT_EQ(session->statistics().bufferAllocations, before.bufferAllocations);

    // A single projection binding can address a sinogram with more than 16 blocks.
    const auto last = session->allocateSinogram({ 4, 3, 17 }, 1).slice(16);
    const std::vector<float> input(12, 7.25f);
    std::vector<float> output(12);
    session->upload(input, last);
    EXPECT_THROW(session->upload(std::span(input).first(11), last), InvalidArgument);
    EXPECT_THROW(session->download(last, std::span(output).first(11)), InvalidArgument);
    EXPECT_EQ(output.front(), 0);
    VulkanExecutionSession other(LIBCBCT_SLANG_KERNEL_DIR);
    EXPECT_THROW(other.upload(input, last), InvalidArgument);
    EXPECT_THROW(other.download(last, output), InvalidArgument);
    EXPECT_THROW(session->zero(other.allocateVolume({ 1, 1, 1 })), InvalidArgument);
    session->download(last, output);
    EXPECT_EQ(input, output);
    session->zero(session->allocateVolume({ 2, 2, 5 }, 2));
    EXPECT_NO_THROW(session->synchronize());
}

TEST_F(VulkanOperators, ValidatesTotalDescriptorCountAndFixedArrayLength) {
    VulkanComputeContext context;
    const std::array counts{ context.deviceInfo().maxStorageDescriptors, 1u };
    EXPECT_THROW(context.createKernel("missing.spv", counts, 4), InvalidArgument);
    EXPECT_THROW(context.createKernel("missing.spv", std::array{ 1u, 0u }, 4), InvalidArgument);
    SlangSpirvKernel kernel(context, LIBCBCT_SLANG_KERNEL_DIR, "backProjectionBlocksKernel");
    auto dummy = context.createBuffer(4);
    EXPECT_THROW(dummy.range(0, 0), InvalidArgument);
    EXPECT_THROW(dummy.range(0, 8), InvalidArgument);
    EXPECT_THROW(kernel.setBuffer("volume", dummy), InvalidArgument);
    std::vector<VulkanComputeBuffer> buffers(16, dummy);
    EXPECT_THROW(kernel.setBufferArray("filtered", buffers), InvalidArgument);
    EXPECT_NO_THROW(kernel.setBufferArray("volume", buffers));
    buffers.push_back(dummy);
    EXPECT_THROW(kernel.setBufferArray("volume", buffers), InvalidArgument);
}

TEST_F(VulkanOperators, WeightOverwritesPaddedRowsAndReadsEverySinogramBlock) {
    const auto geometry = testing_utils::rectangularFdkGeometry();
    auto input = testing_utils::rectangularFdkInput();
    std::fill_n(input.ptr() + 6 * 17 * 19, 17 * 19, 0.0f);
    VulkanWeightAndPad weight(*session, geometry);
    ASSERT_EQ(weight.paddedWidth(), 64u);
    auto projections = session->allocateSinogram({ 17, 19, 7 }, 3);
    auto output = session->allocateSinogram({ 64, 19, 7 }, 2);
    std::vector<float> actual(64 * 19 * 7, -11.0f);
    session->upload(input.elements(), projections);
    session->upload(actual, output);
    const auto before = session->statistics();
    for (int p = 0; p < 7; ++p) {
        weight.apply(projections.slice(p), output.slice(p));
    }
    EXPECT_EQ(session->statistics().bufferAllocations, before.bufferAllocations);
    EXPECT_EQ(session->statistics().transferBytes, before.transferBytes);
    session->download(output, actual);
    double maximum = 0.0;
    for (int p = 0; p < 7; ++p) {
        for (int y = 0; y < 19; ++y) {
            for (int x = 0; x < 64; ++x) {
                const auto value = actual[(p * 19 + y) * 64 + x];
                ASSERT_TRUE(std::isfinite(value));
                if (x >= 17 || p == 6) {
                    ASSERT_EQ(value, 0.0f);
                } else {
                    const auto expected = input(x, y, p) * reference::cosineWeight(geometry, x, y);
                    maximum = std::max(maximum, std::abs(value - expected));
                }
            }
        }
    }
    RecordProperty("max_error", std::format("{:.9g}", maximum));
    EXPECT_LT(maximum, 2e-7);
    // The final view is zero. Reusing the first destination must clear both regions.
    weight.apply(projections.slice(6), output.slice(0));
    session->download(output.slice(0), std::span(actual).first(64 * 19));
    for (std::size_t i = 0; i < 64 * 19; ++i) {
        ASSERT_EQ(actual[i], 0.0f);
    }
}

TEST_F(VulkanOperators, BothFiltersPreserveFullInverseAndLeftCrop) {
    const auto geometry = testing_utils::rectangularFdkGeometry();
    const auto input = testing_utils::rectangularFdkInput();
    const double pitch = static_cast<double>(geometry.pixSize.x) * geometry.sod / geometry.sdd;
    auto padded = session->allocateProjection({ 64, 19 });
    auto filtered = session->allocateProjection({ 17, 19 });
    for (auto type : { RampFilter::RamLak, RampFilter::SheppLogan }) {
        VulkanProjectionFilter filter(*session, geometry, type);
        double fullError = 0, cropError = 0;
        for (int p : { 0, 6 }) {
            std::vector<float> row(64 * 19), crop(17 * 19);
            for (int y = 0; y < 19; ++y) {
                for (int x = 0; x < 17; ++x) {
                    row[y * 64 + x] = static_cast<float>(input(x, y, p) * reference::cosineWeight(geometry, x, y));
                }
            }
            const auto expected = directFilteredRows(row, 64, pitch, type);
            session->upload(row, padded);
            const auto before = session->statistics();
            filter.apply(padded, filtered);
            EXPECT_EQ(session->statistics().bufferAllocations, before.bufferAllocations);
            EXPECT_EQ(session->statistics().transferBytes, before.transferBytes);
            session->download(padded, row);
            session->download(filtered, crop);
            fullError = std::max(fullError, maximumError(row, expected));
            cropError =
                std::max(cropError, maximumError(crop, reference::filteredProjection(input, geometry, p, type)));
            for (int y = 0; y < 19; ++y) {
                for (int x = 0; x < 17; ++x) {
                    ASSERT_EQ(crop[y * 17 + x], row[y * 64 + x]);
                }
            }
        }
        const std::string name = type == RampFilter::RamLak ? "ramlak" : "shepp";
        RecordProperty(name + "_full", std::format("{:.9g}", fullError));
        RecordProperty(name + "_crop", std::format("{:.9g}", cropError));
        EXPECT_LT(fullError, 1e-6);
        EXPECT_LT(cropError, 1e-6);
    }
}

TEST_F(VulkanOperators, BackprojectionUsesGlobalCoordinatesAndAccumulatesAcrossBlockBoundaries) {
    const auto geometry = testing_utils::rectangularFdkGeometry();
    const auto input = testing_utils::rectangularFdkInput();
    auto filtered = session->allocateProjection({ 17, 19 });
    const auto frame = input.elements().first(17 * 19);
    session->upload(frame, filtered);
    const std::vector<double> projection(frame.begin(), frame.end());
    std::vector<float> initial(17 * 19 * 5, 0.125f);
    VolumeF64 referenceVolume(17, 19, 5);
    std::copy(initial.begin(), initial.end(), referenceVolume.ptr());
    for (float angle : { 0.31f, 1.23f }) {
        reference::backprojectAdd(projection, geometry, angle, 0.25f, referenceVolume);
    }
    VulkanFdkBackprojection back(*session, geometry);
    std::vector<float> first;
    double maximum = 0;
    for (int depth : { 5, 2, 1, 5 }) {
        auto volume = session->allocateVolume({ 17, 19, 5 }, depth);
        session->upload(initial, volume);
        const auto before = session->statistics();
        for (float angle : { 0.31f, 1.23f }) {
            back.accumulate(filtered, volume, angle, 0.25f);
        }
        EXPECT_EQ(session->statistics().transferBytes, before.transferBytes);
        EXPECT_EQ(session->statistics().bufferAllocations, before.bufferAllocations);
        std::vector<float> actual(initial.size());
        session->download(volume, actual);
        maximum = std::max(maximum, maximumError(actual, referenceVolume.elements()));
        if (first.empty()) {
            first = actual;
        }
        EXPECT_EQ(first, actual);
    }
    RecordProperty("max_error", std::format("{:.9g}", maximum));
    EXPECT_LT(maximum, 1e-6);
}

TEST_F(VulkanOperators, DetectorEdgesAndOrderedDispatchesAcrossDescriptorPools) {
    // The five voxel centers project exactly to v = -1, 0, 1, 2, 3.
    const Geometry geometry(vec2i(2, 2), vec2f(1, 2), vec3i(1, 1, 5), 100, 400);
    auto volume = session->allocateVolume({ 1, 1, 5 }, 2);
    session->zero(volume);
    {
        VulkanFdkBackprojection back(*session, geometry);
        auto projection = session->allocateProjection({ 2, 2 });
        const std::array values{ 2.0f, 2.0f, 4.0f, 4.0f };
        session->upload(values, projection);
        // 129 sets of 17 descriptors exceed both limits of the first pool.
        for (int i = 0; i < 129; ++i) {
            back.accumulate(projection, volume, 0, 0.5f);
        }
    }
    // The recorded batch retains all pipelines, input and dummy descriptors.
    std::array<float, 5> output{};
    session->download(volume, output);
    EXPECT_EQ(output, (std::array{ 0.0f, 64.5f, 193.5f, 0.0f, 0.0f }));
}

TEST_F(VulkanOperators, AllSixteenDescriptorsReceiveTheirOwnSlice) {
    // Large vertical pitch keeps all 16 slices in the detector. A linear
    // detector ramp gives each slice a distinct, exactly representable value.
    const Geometry geometry(vec2i(2, 2), vec2f(1, 32), vec3i(1, 1, 16), 100, 400);
    VulkanFdkBackprojection back(*session, geometry);
    auto projection = session->allocateProjection({ 2, 2 });
    const std::array values{ 1.0f, 1.0f, 2.0f, 2.0f };
    session->upload(values, projection);
    auto volume = session->allocateVolume({ 1, 1, 16 }, 1);
    session->zero(volume);
    back.accumulate(projection, volume, 0, 1);
    std::array<float, 16> output{};
    session->download(volume, output);
    for (int z = 0; z < 16; ++z) {
        EXPECT_EQ(output[z], 1.5f + (z - 7.5f) / 16);
    }
}

TEST_F(VulkanOperators, SiddonMatchesIndependentWeightsAndAdjointAcrossBlocks) {
    const Geometry g(vec2i(11, 9), vec2f(1.1f, 1.7f), vec3i(7, 5, 5), 9, 16);
    const std::array angles{ 0.0f, 0.341f, -0.74f, 2.28f, 3.13f };
    const VulkanSiddonProjector projector(*session, g);
    constexpr int pixels = 11 * 9, voxels = 7 * 5 * 5;
    std::vector<float> x(voxels), y(pixels * angles.size());
    for (int i = 0; i < voxels; ++i) {
        x[i] = (i * 7 % 19 - 9) * 0.0125f;
    }
    for (std::size_t i = 0; i < y.size(); ++i) {
        y[i] = (int(i * 13 % 29) - 14) * 0.0075f;
    }
    std::vector<double> expectedAx(y.size()), expectedAty(x.size());
    for (std::size_t i = 0; i < angles.size(); ++i) {
        testing_utils::visitSiddonWeights(g, angles[i], [&](int pixel, int voxel, double length) {
            expectedAx[i * pixels + pixel] += length * x[voxel];
            expectedAty[voxel] += length * y[i * pixels + pixel];
        });
    }

    auto data = session->allocateSinogram({ 11, 9, angles.size() }, 2);
    auto forward = session->allocateSinogram({ 11, 9, angles.size() }, 3);
    session->upload(y, data);
    double forwardError = 0, adjointError = 0, dotError = 0;
    for (const int depth : { 0, 1, 2 }) {
        SCOPED_TRACE(depth);
        auto volume = session->allocateVolume({ 7, 5, 5 }, depth);
        auto adjoint = session->allocateVolume({ 7, 5, 5 }, depth);
        std::vector<float> ax(y.size(), -99.0f), aty(x.size());
        session->upload(x, volume);
        session->upload(ax, forward);
        session->zero(adjoint);
        const auto before = session->statistics();
        for (std::size_t i = 0; i < angles.size(); ++i) {
            projector.project(volume, forward.slice(i), angles[i]);
            projector.adjointAdd(data.slice(i), adjoint, angles[i]);
            // Also exercise periodic submission with a final partial batch.
            if (depth == 1 && (i + 1) % 2 == 0) {
                session->synchronize();
            }
        }
        EXPECT_EQ(session->statistics().bufferAllocations, before.bufferAllocations);
        EXPECT_EQ(session->statistics().transferBytes, before.transferBytes);
        session->download(forward, ax);
        session->download(adjoint, aty);
        forwardError = std::max(forwardError, maximumError(ax, expectedAx));
        adjointError = std::max(adjointError, maximumError(aty, expectedAty));
        double lhs = 0, rhs = 0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            lhs += double(ax[i]) * y[i];
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
            rhs += double(aty[i]) * x[i];
        }
        dotError = std::max(dotError, std::abs(lhs - rhs));
        EXPECT_LT(forwardError, 1e-6);
        EXPECT_LT(adjointError, 1e-6);
        EXPECT_LT(dotError, 1e-6);
    }
    RecordProperty("max_forward_error", std::format("{:.9g}", forwardError));
    RecordProperty("max_adjoint_error", std::format("{:.9g}", adjointError));
    RecordProperty("max_dot_error", std::format("{:.9g}", dotError));
}

TEST_F(VulkanOperators, SiddonKeepsGrazingRaysMatchedAcrossDifferentBlockDepths) {
    // The ray to the last detector row crosses a Z block boundary before y=0.
    // At block entry, adding the Y grid offset rounds the coordinate to 4.
    const Geometry g(vec2i(1, 3), vec2f(8, 2.5f), vec3i(4, 8, 6), 4, 8);
    const VulkanSiddonProjector projector(*session, g);
    constexpr float theta = -1e-7f;
    std::array<float, 4 * 8 * 6> x{}, aty{};
    for (int i = 0; i < 4 * 8 * 6; ++i) {
        x[i] = (i / 4) % 8 == 3 ? 1.0f : 0.0f;
    }
    const std::array y{ 0.0f, 0.0f, 1.0f };
    std::array<float, 3> ax{};
    auto input = session->allocateProjection({ 1, 3 });
    auto output = session->allocateProjection({ 1, 3 });
    session->upload(y, input);
    const double expected = 2.0 * std::hypot(1.0, 1.25 / 4.0);
    for (const auto &[forwardDepth, adjointDepth] : { std::pair{ 1, 6 }, std::pair{ 6, 1 } }) {
        SCOPED_TRACE(forwardDepth);
        auto volume = session->allocateVolume({ 4, 8, 6 }, forwardDepth);
        auto adjoint = session->allocateVolume({ 4, 8, 6 }, adjointDepth);
        session->upload(x, volume);
        session->zero(adjoint);
        projector.project(volume, output, theta);
        projector.adjointAdd(input, adjoint, theta);
        session->download(output, ax);
        session->download(adjoint, aty);
        double dot = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            dot += double(x[i]) * aty[i];
        }
        EXPECT_NEAR(ax[2], expected, 1e-6);
        EXPECT_NEAR(dot, expected, 1e-6);
        EXPECT_NEAR(ax[2], dot, 1e-6);
    }
}

TEST_F(VulkanOperators, SiddonFootprintFollowsVox2Pix) {
    // A voxel covers about 32 x 16 pixels at isocenter. A fine detector
    // keeps sampling bias small compared with a change of axis or rotation.
    constexpr int width = 256, height = 160;
    const Geometry g(vec2i(width, height), vec2f(0.125f, 0.25f), vec3i(8, 8, 8), 500, 1000);
    const VulkanSiddonProjector projector(*session, g);
    const vec3i voxel(5, 3, 5);
    std::vector<float> x(8 * 8 * 8), pixels(width * height);
    x[(voxel.z * 8 + voxel.y) * 8 + voxel.x] = 1;
    auto volume = session->allocateVolume({ 8, 8, 8 }, 3);
    auto view = session->allocateProjection({ width, height });
    session->upload(x, volume);
    for (const float theta : { 0.0f, -0.55f, 0.9f, static_cast<float>(kHalfPi), static_cast<float>(kPi) }) {
        SCOPED_TRACE(theta);
        projector.project(volume, view, theta);
        session->download(view, pixels);
        double total = 0, u = 0, v = 0;
        for (int i = 0; i < width * height; ++i) {
            total += pixels[i];
            u += (i % width + 0.5) * pixels[i];
            v += (i / width + 0.5) * pixels[i];
        }
        ASSERT_GT(total, 0);
        const auto expected = vox2pix(voxel, theta, g);
        EXPECT_NEAR(u / total, expected.x, 0.25);
        EXPECT_NEAR(v / total, expected.y, 0.25);
    }
}

TEST_F(VulkanOperators, SiddonParallelRaysUseHalfOpenFacesAndAccumulateOnDevice) {
    // Voxel pitch is one. A ray on the middle Z face belongs to the second block.
    const Geometry g(vec2i(1, 1), vec2f(8, 8), vec3i(4, 2, 2), 10, 20);
    const VulkanSiddonProjector projector(*session, g);
    auto volume = session->allocateVolume({ 4, 2, 2 }, 1);
    auto result = session->allocateVolume({ 4, 2, 2 }, 1);
    auto views = session->allocateSinogram({ 1, 1, 4 }, 2);
    const float pi = kPi, halfPi = kHalfPi;
    const std::array angles{ 0.0f, pi, halfPi, -halfPi };
    std::array<float, 16> values{}, actual{};
    for (int i = 0; i < 16; ++i) {
        values[i] = float(i);
    }
    session->upload(values, volume);
    session->upload(values, result);
    for (std::size_t i = 0; i < angles.size(); ++i) {
        projector.project(volume, views.slice(i), angles[i]);
        projector.adjointAdd(views.slice(i), result, angles[i]);
    }
    std::array<float, 4> projected{};
    session->download(views, projected);
    session->download(result, actual);
    const std::array expected{ 54.0f, 54.0f, 24.0f, 24.0f };
    EXPECT_EQ(projected, expected);
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(actual[i], values[i] + (i >= 12 ? 108 : 0) + (i == 10 || i == 14 ? 48 : 0));
    }
}

TEST_F(VulkanOperators, SiddonCrossesTiedPlanesAndClipsToFiniteSegments) {
    const Geometry g(vec2i(1, 1), vec2f(6, 6), vec3i(3, 3, 3), 10, 20);
    const Geometry shortRay(vec2i(1, 1), vec2f(12, 12), vec3i(3, 3, 3), 1, 2);
    auto volume = session->allocateVolume({ 3, 3, 3 }, 2);
    auto views = session->allocateSinogram({ 1, 1, 2 });
    std::vector<float> values(27, -10.0f);
    values[11] = 1;
    values[13] = 2;
    values[15] = 3;
    session->upload(values, volume);
    VulkanSiddonProjector(*session, g).project(volume, views.slice(0), static_cast<float>(kPi) / 4);
    VulkanSiddonProjector(*session, shortRay).project(volume, views.slice(1), 0);
    std::array<float, 2> output{};
    session->download(views, output);
    EXPECT_NEAR(output[0], 6 * std::sqrt(2.0), 1e-6);
    EXPECT_EQ(output[1], 4.0f);
}

TEST_F(VulkanOperators, SiddonAdjointAccumulatesAcrossWorkgroups) {
    // Every ray crosses the same unit voxel. At this source distance all
    // path lengths round to one, so a missing atomic update is observable.
    const Geometry g(vec2i(33, 33), vec2f(2.0f / 33, 2.0f / 33), vec3i(1, 1, 1), 10000, 20000);
    auto projection = session->allocateProjection({ 33, 33 });
    auto volume = session->allocateVolume({ 1, 1, 1 });
    session->upload(std::vector<float>(33 * 33, 1.0f), projection);
    std::array value{ 0.25f };
    session->upload(value, volume);
    VulkanSiddonProjector(*session, g).adjointAdd(projection, volume, 0);
    session->download(volume, value);
    EXPECT_EQ(value[0], 33 * 33 + 0.25f);
}

TEST_F(VulkanOperators, SiddonRejectsInvalidInputsBeforeRecording) {
    const Geometry g(vec2i(3, 2), vec2f(1, 1), vec3i(3, 2, 2), 100, 400);
    auto invalid = g;
    invalid.sod = 0;
    EXPECT_THROW(VulkanSiddonProjector(*session, invalid), InvalidArgument);
    invalid = g;
    invalid.pixSize.y = std::numeric_limits<float>::infinity();
    EXPECT_THROW(VulkanSiddonProjector(*session, invalid), InvalidArgument);
    invalid = g;
    invalid.volSize.z = -1;
    EXPECT_THROW(VulkanSiddonProjector(*session, invalid), InvalidArgument);
    const VulkanSiddonProjector projector(*session, g);
    auto volume = session->allocateVolume({ 3, 2, 2 });
    auto projection = session->allocateProjection({ 3, 2 });
    auto wrong = session->allocateVolume({ 2, 3, 2 });
    VulkanExecutionSession other;
    auto foreign = other.allocateProjection({ 3, 2 });
    EXPECT_THROW(projector.project(volume, foreign, 0), InvalidArgument);
    EXPECT_THROW(projector.adjointAdd(foreign, volume, 0), InvalidArgument);
    EXPECT_THROW(projector.project(volume, volume.slice(0), 0), InvalidArgument);
    EXPECT_THROW(projector.adjointAdd(volume.slice(1), volume, 0), InvalidArgument);
    EXPECT_THROW(projector.project(wrong, projection, 0), InvalidArgument);
    EXPECT_THROW(projector.adjointAdd(wrong.slice(0), volume, 0), InvalidArgument);
    EXPECT_THROW(projector.project(volume, projection, std::numeric_limits<float>::quiet_NaN()), InvalidArgument);
}

TEST_F(VulkanOperators, RejectsInvalidOperatorArgumentsBeforeWrites) {
    const Geometry geometry(vec2i(3, 2), vec2f(1, 1), vec3i(3, 2, 2), 100, 400);
    VulkanWeightAndPad weight(*session, geometry);
    VulkanProjectionFilter filter(*session, geometry, RampFilter::RamLak);
    VulkanFdkBackprojection back(*session, geometry);
    auto padded = session->allocateProjection({ 8, 2 });
    auto wrong = session->allocateProjection({ 2, 3 });
    auto volume = session->allocateVolume({ 3, 2, 2 });
    const std::vector<float> initial(16, -7);
    session->upload(initial, padded);
    VulkanExecutionSession other(LIBCBCT_SLANG_KERNEL_DIR);
    auto foreign = other.allocateProjection({ 3, 2 });
    EXPECT_THROW(weight.apply(foreign, padded), InvalidArgument);
    EXPECT_THROW(weight.apply(wrong, padded), InvalidArgument);
    EXPECT_THROW(filter.apply(padded, foreign), InvalidArgument);
    EXPECT_THROW(filter.apply(padded, wrong), InvalidArgument);
    EXPECT_THROW(back.accumulate(volume.slice(0), volume, 0, 1), InvalidArgument);
    EXPECT_THROW(back.accumulate(foreign, volume, 0, 1), InvalidArgument);
    EXPECT_THROW(
        back.accumulate(session->allocateProjection({ 3, 2 }), volume, 0, std::numeric_limits<float>::infinity()),
        InvalidArgument);
    std::vector<float> output(initial.size());
    session->download(padded, output);
    EXPECT_EQ(output, initial);
}

}  // namespace
}  // namespace libcbct::tests
