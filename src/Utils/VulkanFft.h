#pragma once

#include "VulkanCompute.h"

namespace libcbct {

// Batched, unnormalized FP32 transforms of power-of-two detector rows.
// All buffers in one call must be disjoint. Execution stays on the GPU.
class LIBCBCT_API VulkanFftPlan {
public:
    // An empty directory selects the kernels generated when the library was built.
    VulkanFftPlan(const VulkanComputeContext &context, const std::filesystem::path &kernelDirectory, int length,
                  int rows);
    ~VulkanFftPlan();
    VulkanFftPlan(const VulkanFftPlan &) = delete;
    VulkanFftPlan &operator=(const VulkanFftPlan &) = delete;

    // Compact rows hold N/2+1 complex bins, including DC and Nyquist.
    // R2C scratch and real rows each hold N floats. Sizes cover all rows.
    // C2R ignores the imaginary parts at the endpoints. C2R(R2C(x)) = N*x.
    std::size_t spectrumBytes() const noexcept;
    std::size_t workspaceBytes() const noexcept;
    void r2c(VulkanComputeBatch &batch, const VulkanComputeBuffer &realInput, const VulkanComputeBuffer &spectrum,
             const VulkanComputeBuffer &workspace);
    void c2r(VulkanComputeBatch &batch, const VulkanComputeBuffer &spectrum, const VulkanComputeBuffer &realOutput);

    // Full-length spectrum and complex inverse for existing callers.
    void forward(VulkanComputeBatch &batch, const VulkanComputeBuffer &realInput, const VulkanComputeBuffer &spectrum);
    void inverse(VulkanComputeBatch &batch, const VulkanComputeBuffer &spectrum,
                 const VulkanComputeBuffer &complexOutput);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace libcbct
