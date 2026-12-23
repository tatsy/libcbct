#include "VulkanFft.h"

#include <bit>
#include <limits>

#include "SlangSpirvKernel.h"

namespace libcbct {

struct VulkanFftPlan::State {
    int length;
    int rows;
    SlangSpirvKernel prepareReal;
    SlangSpirvKernel prepareComplex;
    SlangSpirvKernel realSpectrum;
    SlangSpirvKernel stage;

    State(const VulkanComputeContext &context, const std::filesystem::path &directory, int n, int h)
        : length(n)
        , rows(h)
        , prepareReal(context, directory, "fftPrepareRealKernel")
        , prepareComplex(context, directory, "fftPrepareComplexKernel")
        , realSpectrum(context, directory, "fftRealSpectrumKernel")
        , stage(context, directory, "fftStageKernel") {
        for (auto *kernel : { &prepareReal, &prepareComplex, &realSpectrum, &stage }) {
            kernel->setUniform("detHeight", rows);
        }
        const auto bits = std::countr_zero(static_cast<unsigned int>(n));
        prepareComplex.setUniform("length", n);
        prepareComplex.setUniform("bitCount", bits);
        realSpectrum.setUniform("halfLength", n / 2);
        realSpectrum.setUniform("bitCount", bits - 1);
    }

    std::array<std::uint32_t, 3> groups(int width) const {
        return { static_cast<std::uint32_t>((width + 15) / 16), static_cast<std::uint32_t>((rows + 15) / 16), 1 };
    }

    void stages(VulkanComputeBatch &batch, const VulkanComputeBuffer &spectrum, int width, bool inverse) {
        stage.setBuffer("spectrum", spectrum);
        stage.setUniform("length", width);
        stage.setUniform("inverse", inverse ? 1 : 0);
        for (int half = 1; half < width; half *= 2) {
            stage.setUniform("halfSpan", half);
            stage.dispatch(batch, groups(width / 2));
        }
    }

    void transformReal(VulkanComputeBatch &batch, const VulkanComputeBuffer &input, const VulkanComputeBuffer &output,
                       bool packed) {
        const auto width = packed ? length / 2 : length;
        prepareReal.setBuffer("padded", input);
        prepareReal.setBuffer("spectrum", output);
        prepareReal.setUniform("length", width);
        prepareReal.setUniform("bitCount", std::countr_zero(static_cast<unsigned int>(width)));
        prepareReal.setUniform("packed", packed ? 1 : 0);
        prepareReal.dispatch(batch, groups(width));
        stages(batch, output, width, false);
    }

    void convertSpectrum(VulkanComputeBatch &batch, const VulkanComputeBuffer &input, const VulkanComputeBuffer &output,
                         bool inverse) {
        realSpectrum.setBuffer("input", input);
        realSpectrum.setBuffer("output", output);
        realSpectrum.setUniform("inverse", inverse ? 1 : 0);
        realSpectrum.dispatch(batch, groups(length / 2));
    }
};

VulkanFftPlan::VulkanFftPlan(const VulkanComputeContext &context, const std::filesystem::path &directory, int length,
                             int rows) {
    if (length < 2 || !std::has_single_bit(static_cast<unsigned int>(length)) || rows <= 0
        || static_cast<std::uint64_t>(length) * rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw InvalidArgument("Vulkan FFT requires power-of-two rows and 32-bit indexing");
    }
    if (static_cast<std::uint64_t>(length + 2) * rows * sizeof(float) > context.deviceInfo().maxStorageBufferBytes) {
        throw InvalidArgument("Vulkan FFT buffers exceed the device's storage-buffer range");
    }
    state_ = std::make_unique<State>(context, directory, length, rows);
}

VulkanFftPlan::~VulkanFftPlan() = default;

std::size_t VulkanFftPlan::spectrumBytes() const noexcept {
    return static_cast<std::size_t>(state_->length + 2) * state_->rows * sizeof(float);
}

std::size_t VulkanFftPlan::workspaceBytes() const noexcept {
    return static_cast<std::size_t>(state_->length) * state_->rows * sizeof(float);
}

void VulkanFftPlan::r2c(VulkanComputeBatch &batch, const VulkanComputeBuffer &input,
                        const VulkanComputeBuffer &spectrum, const VulkanComputeBuffer &workspace) {
    if (input.size() != workspaceBytes() || spectrum.size() != spectrumBytes() || workspace.size() != workspaceBytes()
        || input.overlaps(workspace) || input.overlaps(spectrum) || workspace.overlaps(spectrum)) {
        throw InvalidArgument("Vulkan R2C requires disjoint buffers of the planned sizes");
    }
    state_->transformReal(batch, input, workspace, true);
    state_->convertSpectrum(batch, workspace, spectrum, false);
}

void VulkanFftPlan::c2r(VulkanComputeBatch &batch, const VulkanComputeBuffer &spectrum,
                        const VulkanComputeBuffer &output) {
    if (spectrum.size() != spectrumBytes() || output.size() != workspaceBytes() || spectrum.overlaps(output)) {
        throw InvalidArgument("Vulkan C2R requires disjoint buffers of the planned sizes");
    }
    // Complex pairs in the inverse transform already have the even/odd real row layout.
    state_->convertSpectrum(batch, spectrum, output, true);
    state_->stages(batch, output, state_->length / 2, true);
}

void VulkanFftPlan::forward(VulkanComputeBatch &batch, const VulkanComputeBuffer &input,
                            const VulkanComputeBuffer &spectrum) {
    if (input.size() != workspaceBytes() || spectrum.size() != 2 * workspaceBytes() || input.overlaps(spectrum)) {
        throw InvalidArgument("Vulkan FFT requires disjoint buffers of the planned sizes");
    }
    state_->transformReal(batch, input, spectrum, false);
}

void VulkanFftPlan::inverse(VulkanComputeBatch &batch, const VulkanComputeBuffer &spectrum,
                            const VulkanComputeBuffer &output) {
    const auto bytes = 2 * workspaceBytes();
    if (spectrum.size() != bytes || output.size() != bytes || spectrum.overlaps(output)) {
        throw InvalidArgument("Vulkan FFT inverse requires distinct buffers of the planned size");
    }
    state_->prepareComplex.setBuffer("input", spectrum);
    state_->prepareComplex.setBuffer("output", output);
    state_->prepareComplex.dispatch(batch, state_->groups(state_->length));
    state_->stages(batch, output, state_->length, true);
}

}  // namespace libcbct
