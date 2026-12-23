#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <complex>
#include <format>
#include <optional>
#include <random>

#include "Phantom.h"
#include "FdkReference.h"
#include "Reconstruction/Feldkamp.h"
#include "Utils/SlangSpirvKernel.h"
#include "Utils/VulkanFft.h"

namespace libcbct::tests {

using namespace testing_utils;

namespace {

class VulkanKernelTest : public ::testing::Test {
protected:
    std::optional<VulkanComputeContext> context;
    void SetUp() override {
        try {
            context.emplace();
        } catch (const VulkanUnavailable &error) {
            GTEST_SKIP() << error.what();
        }
    }
};

TEST_F(VulkanKernelTest, BatchedFftMatchesDirectDftAndUnnormalizedInverse) {
    for (const int length : { 2, 16, 64, 256 }) {
        SCOPED_TRACE(length);
        constexpr int rows = 3;
        std::vector<float> values(length * rows);
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = (static_cast<int>(i % 17) - 8) * 0.025f;
        const auto realBytes = values.size() * sizeof(float), complexBytes = realBytes * 2;
        const auto upload = context->createBuffer(realBytes, VulkanBufferMemory::Upload);
        const auto input = context->createBuffer(realBytes);
        const auto spectrum = context->createBuffer(complexBytes);
        const auto inverse = context->createBuffer(complexBytes);
        const auto forwardReadback = context->createBuffer(complexBytes, VulkanBufferMemory::Readback);
        const auto inverseReadback = context->createBuffer(complexBytes, VulkanBufferMemory::Readback);
        upload.write(std::as_bytes(std::span(values)));
        VulkanFftPlan fft(*context, LIBCBCT_SLANG_KERNEL_DIR, length, rows);
        auto batch = context->createBatch();
        batch.copy(upload, input, realBytes);
        fft.forward(batch, input, spectrum);
        batch.copy(spectrum, forwardReadback, complexBytes);
        fft.inverse(batch, spectrum, inverse);
        batch.copy(inverse, inverseReadback, complexBytes);
        batch.submitAndWait();
        std::vector<std::complex<float>> actual(values.size()), recovered(values.size());
        static_assert(sizeof(std::complex<float>) == 2 * sizeof(float));
        forwardReadback.read(std::as_writable_bytes(std::span(actual)));
        inverseReadback.read(std::as_writable_bytes(std::span(recovered)));
        for (int row = 0; row < rows; ++row) {
            for (int k = 0; k < length; ++k) {
                std::complex<double> expected{};
                for (int j = 0; j < length; ++j) {
                    const double theta = -static_cast<double>(libcbct::kTwoPi) * k * j / length;
                    expected += static_cast<double>(values[row * length + j])
                                * std::complex<double>(std::cos(theta), std::sin(theta));
                }
                EXPECT_NEAR(actual[row * length + k].real(), expected.real(), 1e-5);
                EXPECT_NEAR(actual[row * length + k].imag(), expected.imag(), 1e-5);
                EXPECT_NEAR(recovered[row * length + k].real() / length, values[row * length + k], 1e-6);
                EXPECT_NEAR(recovered[row * length + k].imag() / length, 0.0f, 1e-6);
            }
        }
    }
}

TEST_F(VulkanKernelTest, RealFftMatchesDftAndUnnormalizedRoundTrip) {
    constexpr int rows = 3;
    double maxBinError = 0, maxRoundTripError = 0;
    for (const int n : { 2, 4, 8, 32, 256, 1024 }) {
        SCOPED_TRACE(n);
        VulkanFftPlan fft(*context, LIBCBCT_SLANG_KERNEL_DIR, n, rows);
        const int bins = n / 2 + 1;
        ASSERT_EQ(fft.spectrumBytes(), rows * bins * sizeof(std::complex<float>));
        ASSERT_EQ(fft.workspaceBytes(), rows * n * sizeof(float));
        std::vector<float> values(rows * n);
        for (int j = 0; j < n; ++j) {
            values[j] = 0.125f;
            values[n + j] = j % 2 ? -0.25f : 0.25f;
            values[2 * n + j] = ((j * 13) % 23 - 11) * 0.01f;
        }
        const auto input = context->createBuffer(fft.workspaceBytes(), VulkanBufferMemory::Upload);
        const auto work = context->createBuffer(fft.workspaceBytes());
        const auto spectrum = context->createBuffer(fft.spectrumBytes(), VulkanBufferMemory::Readback);
        const auto inverse = context->createBuffer(fft.workspaceBytes(), VulkanBufferMemory::Readback);
        input.write(std::as_bytes(std::span(values)));
        auto batch = context->createBatch();
        fft.r2c(batch, input, spectrum, work);
        fft.c2r(batch, spectrum, inverse);
        batch.submitAndWait();
        std::vector<std::complex<float>> actual(rows * bins);
        std::vector<float> recovered(rows * n);
        spectrum.read(std::as_writable_bytes(std::span(actual)));
        inverse.read(std::as_writable_bytes(std::span(recovered)));
        for (int row = 0; row < rows; ++row) {
            for (int k = 0; k < bins; ++k) {
                std::complex<double> expected{};
                for (int j = 0; j < n; ++j) {
                    const double theta = -static_cast<double>(kTwoPi) * k * j / n;
                    expected += static_cast<double>(values[row * n + j]) * std::polar(1.0, theta);
                }
                const auto bin = actual[row * bins + k];
                // Unnormalized spectral peaks grow with N. Retain an absolute bound near zero.
                EXPECT_NEAR(bin.real(), expected.real(), std::max(1e-5, 1e-6 * std::abs(expected.real())));
                EXPECT_NEAR(bin.imag(), expected.imag(), std::max(1e-5, 1e-6 * std::abs(expected.imag())));
                maxBinError = std::max(maxBinError, std::abs(std::complex<double>(bin) - expected));
                if (k == 0 || k == n / 2) {
                    EXPECT_EQ(bin.imag(), 0.0f);
                }
            }
        }
        for (std::size_t j = 0; j < values.size(); ++j) {
            EXPECT_NEAR(recovered[j] / n, values[j], 1e-6);
            maxRoundTripError = std::max(maxRoundTripError, std::abs(double(recovered[j]) / n - values[j]));
        }
    }
    RecordProperty("max_bin_error", std::format("{:.9g}", maxBinError));
    RecordProperty("max_round_trip_error", std::format("{:.9g}", maxRoundTripError));
}

TEST_F(VulkanKernelTest, LongRealFftRowsPreserveUnitAmplitudeSignals) {
    std::mt19937 generator(23452);
    constexpr int rows = 19;
    for (int n : { 2048, 4096, 8192, 16384 }) {
        SCOPED_TRACE(n);
        VulkanFftPlan fft(*context, LIBCBCT_SLANG_KERNEL_DIR, n, rows);
        std::vector<float> signal(rows * n);
        for (auto &x : signal) {
            x = static_cast<float>(generator()) * 0x1p-31f - 1.0f;
        }
        const auto input = context->createBuffer(fft.workspaceBytes(), VulkanBufferMemory::Upload);
        const auto work = context->createBuffer(fft.workspaceBytes());
        const auto spectrum = context->createBuffer(fft.spectrumBytes());
        const auto output = context->createBuffer(fft.workspaceBytes(), VulkanBufferMemory::Readback);
        input.write(std::as_bytes(std::span(signal)));
        auto batch = context->createBatch();
        fft.r2c(batch, input, spectrum, work);
        fft.c2r(batch, spectrum, output);
        batch.submitAndWait();
        std::vector<float> recovered(signal.size());
        output.read(std::as_writable_bytes(std::span(recovered)));
        double error = 0;
        for (std::size_t i = 0; i < signal.size(); ++i) {
            ASSERT_TRUE(std::isfinite(recovered[i]));
            error = std::max(error, std::abs(double(recovered[i]) / n - signal[i]));
        }
        RecordProperty(std::format("max_error_{}", n), std::format("{:.9g}", error));
        EXPECT_LT(error, 2e-6);
    }
}

TEST_F(VulkanKernelTest, RealInverseIgnoresImaginaryEndpoints) {
    VulkanFftPlan fft(*context, {}, 4, 1);
    const std::array<std::complex<float>, 3> bins{ { { 1, 7 }, { 2, -3 }, { 4, 5 } } };
    const auto spectrum = context->createBuffer(fft.spectrumBytes(), VulkanBufferMemory::Upload);
    const auto inverse = context->createBuffer(fft.workspaceBytes(), VulkanBufferMemory::Readback);
    spectrum.write(std::as_bytes(std::span(bins)));
    auto batch = context->createBatch();
    fft.c2r(batch, spectrum, inverse);
    batch.submitAndWait();
    std::array<float, 4> result{};
    inverse.read(std::as_writable_bytes(std::span(result)));
    const std::array expected{ 9.0f, 3.0f, 1.0f, -9.0f };
    EXPECT_EQ(result, expected);
}

TEST_F(VulkanKernelTest, RealFftRejectsInvalidShapesAndOverlappingRanges) {
    EXPECT_THROW(VulkanFftPlan(*context, "missing-fft-kernel-directory", 8, 1), IOError);
    EXPECT_THROW(VulkanFftPlan(*context, LIBCBCT_SLANG_KERNEL_DIR, 3, 1), InvalidArgument);
    EXPECT_THROW(VulkanFftPlan(*context, LIBCBCT_SLANG_KERNEL_DIR, 8, 0), InvalidArgument);
    VulkanFftPlan fft(*context, LIBCBCT_SLANG_KERNEL_DIR, 16, 2);
    const auto real = context->createBuffer(fft.workspaceBytes());
    const auto spectrum = context->createBuffer(fft.spectrumBytes());
    const auto alias = spectrum.range(0, real.size());
    auto batch = context->createBatch();
    EXPECT_THROW(fft.r2c(batch, real, spectrum, real), InvalidArgument);
    EXPECT_THROW(fft.r2c(batch, real, spectrum, alias), InvalidArgument);
    EXPECT_THROW(fft.r2c(batch, alias, spectrum, real), InvalidArgument);
    EXPECT_THROW(fft.r2c(batch, real, alias, spectrum), InvalidArgument);
    EXPECT_THROW(fft.c2r(batch, spectrum, alias), InvalidArgument);
    EXPECT_THROW(fft.c2r(batch, alias, real), InvalidArgument);
}

TEST_F(VulkanKernelTest, ReflectedBindingsRejectUnknownOrUnassignedArguments) {
    SlangSpirvKernel kernel(*context, LIBCBCT_SLANG_KERNEL_DIR, "weightAndPadKernel");
    const auto buffer = context->createBuffer(16);
    EXPECT_THROW(kernel.setBuffer("missing", buffer), InvalidArgument);
    EXPECT_THROW(kernel.setUniform("detWidth", 1.0), InvalidArgument);
    auto batch = context->createBatch();
    EXPECT_THROW(kernel.dispatch(batch, { 1, 1, 1 }), InvalidArgument);
}

class FeldkampTest : public ::testing::TestWithParam<RampFilter> {
protected:
    std::optional<Feldkamp> fdk;
    void SetUp() override {
        try {
            fdk.emplace(GetParam());
        } catch (const VulkanUnavailable &error) {
            GTEST_SKIP() << error.what();
        }
    }
};

TEST_P(FeldkampTest, ReconstructsSphereAttenuation) {
    const PhantomSetup setup;
    const auto input = makeSphereSinogram(setup, kFdkSpheres);
    const auto volume = fdk->reconstruct(input, setup.geometry());
    EXPECT_LT(maxAbsDiff(volume, fdk_reference::reconstruct(input, setup.geometry(), GetParam())), 1e-6);
    EXPECT_NEAR(meanInsideSphere(volume, setup, kFdkSpheres[0]), 0.02, 0.0002);
    EXPECT_NEAR(meanInsideSphere(volume, setup, kFdkSpheres[1]), 0.02, 0.001);
}

TEST_P(FeldkampTest, UsesExplicitDeviceDirectoryAndFilter) {
    const auto index = fdk->deviceInfo().index;
    const Feldkamp selected(FeldkampOptions{ GetParam(), LIBCBCT_SLANG_KERNEL_DIR, index });
    EXPECT_EQ(selected.deviceInfo().index, index);
    const auto geometry = rectangularFdkGeometry();
    const auto input = rectangularFdkInput();
    const auto actual = selected.reconstruct(input, geometry);
    EXPECT_LT(maxAbsDiff(actual, fdk_reference::reconstruct(input, geometry, GetParam())), 1e-6);
    const Feldkamp missing(FeldkampOptions{ GetParam(), "missing-spirv", index });
    EXPECT_THROW(missing.reconstruct(input, geometry), IOError);
    EXPECT_THROW(fdk->reconstruct(VolumeF32(2, 2, 1), geometry), InvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(Filters, FeldkampTest, ::testing::Values(RampFilter::RamLak, RampFilter::SheppLogan),
                         [](const auto &info) { return info.param == RampFilter::RamLak ? "RamLak" : "SheppLogan"; });

TEST(FeldkampInput, RejectsInvalidFilterAndDevice) {
    EXPECT_THROW((void)Feldkamp(static_cast<RampFilter>(99)), InvalidArgument);
    FeldkampOptions options;
    options.deviceIndex = -2;
    EXPECT_THROW((void)Feldkamp(options), InvalidArgument);
}

}  // namespace

}  // namespace libcbct::tests
