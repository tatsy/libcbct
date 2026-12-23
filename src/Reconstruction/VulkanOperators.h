#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "Common/Api.h"
#include "Operators.h"
#include "ReconstructionBase.h"

namespace libcbct {

struct VulkanDeviceInfo;

// FP32 buffer payloads, including aligned slice strides. The host input and
// output and the driver's own allocations are separate from this estimate.
struct VulkanFdkMemory {
    std::size_t sinogramBytes;
    std::size_t volumeBytes;
    std::size_t workspaceBytes;
    std::size_t stagingBytes;
    std::size_t peakBufferBytes;
    std::size_t volumeBlocks;
    std::size_t slicesPerBlock;
};

// Per reconstruction. Transfers count physical copy sizes, including padding.
struct VulkanFdkStatistics {
    VulkanFdkMemory memory;
    std::uint64_t peakAllocationBytes;
    std::size_t bufferAllocations;
    std::size_t uploadBytes;
    std::size_t readbackBytes;
    std::size_t hostWaits;
    std::size_t loopBufferAllocations;
    std::size_t loopTransferBytes;
    std::size_t loopHostWaits;  // One fence wait per projection batch, including the final batch.
};

// One device and one ordered queue per session. Upload and download are synchronous
// boundaries. Operators only record work. Serialize calls using the same session.
class LIBCBCT_API VulkanExecutionSession {
public:
    explicit VulkanExecutionSession(std::filesystem::path kernelDirectory = {}, int deviceIndex = -1);
    VulkanExecutionSession(const VulkanExecutionSession &) = delete;
    VulkanExecutionSession &operator=(const VulkanExecutionSession &) = delete;

    const ExecutionContext &context() const noexcept;
    const VulkanDeviceInfo &deviceInfo() const;
    ExecutionStatistics statistics() const noexcept;

    ProjectionView allocateProjection(ProjectionView::Shape shape);
    // A zero depth limit uses the largest whole-plane block within the device
    // and session byte limits. Sinograms are bound one slice at a time.
    VolumeView allocateSinogram(VolumeView::Shape shape, std::size_t maxBlockDepth = 0);
    VolumeView allocateVolume(VolumeView::Shape shape, std::size_t maxBlockDepth = 0);

    void upload(std::span<const float> input, ProjectionView destination);
    void upload(std::span<const float> input, VolumeView destination);
    void download(ConstProjectionView source, std::span<float> output);
    void download(ConstVolumeView source, std::span<float> output);
    void zero(VolumeView volume);
    // Submit pending commands and wait for completion. Call periodically
    // when recording many views with individual operators.
    void synchronize();

    // Check shapes and device limits without allocating the tensors.
    VulkanFdkMemory estimateFdkMemory(const Geometry &geometry, std::size_t projections) const;
    VolumeF32 reconstructFdk(const VolumeF32 &sinogram, const Geometry &geometry,
                             RampFilter filter = RampFilter::SheppLogan, VulkanFdkStatistics *report = nullptr);

private:
    std::shared_ptr<detail::VulkanExecutionState> state_;
    friend class VulkanWeightAndPad;
    friend class VulkanProjectionFilter;
    friend class VulkanFdkBackprojection;
    friend class VulkanSiddonProjector;
};

class LIBCBCT_API VulkanWeightAndPad final : public WeightAndPad {
public:
    VulkanWeightAndPad(VulkanExecutionSession &session, const Geometry &geometry);
    ~VulkanWeightAndPad() override;
    std::size_t paddedWidth() const noexcept;
    void apply(ConstProjectionView projection, ProjectionView padded) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class LIBCBCT_API VulkanProjectionFilter final : public ProjectionFilter {
public:
    VulkanProjectionFilter(VulkanExecutionSession &session, const Geometry &geometry, RampFilter filter);
    ~VulkanProjectionFilter() override;
    void apply(ProjectionView padded, ProjectionView filtered) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class LIBCBCT_API VulkanFdkBackprojection final : public FdkBackprojection {
public:
    VulkanFdkBackprojection(VulkanExecutionSession &session, const Geometry &geometry);
    ~VulkanFdkBackprojection() override;
    void accumulate(ConstProjectionView filtered, VolumeView volume, float theta, float scale) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class LIBCBCT_API VulkanSiddonProjector final : public SiddonProjector {
public:
    VulkanSiddonProjector(VulkanExecutionSession &session, const Geometry &geometry);
    ~VulkanSiddonProjector() override;
    void project(ConstVolumeView volume, ProjectionView projection, float theta) const override;
    void adjointAdd(ConstProjectionView projection, VolumeView volume, float theta) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace libcbct
