#include "VulkanOperators.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Common/Constants.h"
#include "Common/ProgressBar.h"
#include "Utils/SlangSpirvKernel.h"
#include "Utils/VulkanFft.h"
#include "detail/FdkRecipe.h"
#include "detail/FdkValidation.h"

namespace libcbct {
namespace {

constexpr std::size_t kVolumeBlocks = LIBCBCT_VOLUME_BLOCKS;
constexpr std::size_t kBlockBytes = std::size_t{ 1 } << 30;
constexpr std::size_t kViewsPerBatch = 16;

// Compute each rotation once per view for both FDK and Siddon.
std::array<float, 2> viewRotation(float theta) {
    const double angle = theta;
    std::array rotation{ static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle)) };
    // Preserve exact parallel rays on voxel faces at cardinal views.
    const double quarter = static_cast<double>(kHalfPi);
    if (std::abs(theta) <= static_cast<float>(kTwoPi)
        && theta == static_cast<float>(std::round(angle / quarter) * quarter)) {
        rotation[0] = std::round(rotation[0]);
        rotation[1] = std::round(rotation[1]);
    }
    return rotation;
}

std::size_t sumBytes(std::initializer_list<std::size_t> sizes) {
    std::size_t total = 0;
    for (auto bytes : sizes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - total) {
            throw InvalidArgument("Vulkan FDK memory requirement overflows size_t");
        }
        total += bytes;
    }
    return total;
}

struct StorageLayout {
    std::size_t plane;
    std::size_t stride;
    std::size_t depth;
    std::size_t blocks;
    std::size_t bytes;
};

// TensorView offsets always refer to packed FP32 data. Physical slices may
// need extra alignment so even an odd-sized detector can be bound directly.
struct VulkanStorage final : detail::BufferStorage {
    VulkanStorage(ExecutionContext context, std::size_t bytes, std::size_t plane, std::size_t stride, std::size_t depth)
        : BufferStorage(std::move(context), bytes)
        , planeBytes(plane)
        , strideBytes(stride)
        , blockDepth(depth) {
    }

    VulkanComputeBuffer slice(std::size_t offset) const {
        const auto plane = offset / planeBytes;
        return blocks.at(plane / blockDepth).range((plane % blockDepth) * strideBytes, planeBytes);
    }

    std::size_t planeBytes;
    std::size_t strideBytes;
    std::size_t blockDepth;
    std::vector<VulkanComputeBuffer> blocks;
};

}  // namespace

namespace detail {

struct VulkanExecutionState {
    ExecutionContext context;
    VulkanComputeContext device;
    std::filesystem::path directory;
    ExecutionStatistics statistics;
    std::size_t hostWaits = 0;
    std::optional<VulkanComputeBatch> pending;

    VulkanExecutionState(ExecutionContext identity, std::filesystem::path path, int index)
        : context(std::move(identity))
        , device(index)
        , directory(std::move(path)) {
        const auto &info = device.deviceInfo();
        if (info.maxWorkGroupInvocations < 256 || info.maxWorkGroupSize[0] < 16 || info.maxWorkGroupSize[1] < 16) {
            throw VulkanUnavailable("Vulkan FDK requires 16 x 16 x 1 compute workgroups");
        }
        if (!info.storageBufferArrayDynamicIndexing) {
            throw VulkanUnavailable("Vulkan FDK requires shaderStorageBufferArrayDynamicIndexing");
        }
        if (info.maxStorageDescriptors < kVolumeBlocks + 1) {
            throw VulkanUnavailable("Vulkan FDK requires " + std::to_string(kVolumeBlocks + 1)
                                    + " storage descriptors, device supports "
                                    + std::to_string(info.maxStorageDescriptors));
        }
    }

    VulkanComputeBatch &batch() {
        if (!pending) {
            pending.emplace(device.createBatch());
        }
        return *pending;
    }

    void synchronize() {
        if (pending) {
            auto commands = std::move(*pending);
            pending.reset();
            commands.submitAndWait();
            ++hostWaits;
        }
    }

    void checkBufferSize(std::size_t bytes) const {
        const auto &info = device.deviceInfo();
        const auto limit = std::min(info.maxAllocationBytes, info.maxStorageBufferBytes);
        if (bytes > limit) {
            throw InvalidArgument("Vulkan FDK buffer requires " + std::to_string(bytes) + " bytes, limit is "
                                  + std::to_string(limit));
        }
    }

    VulkanComputeBuffer buffer(std::size_t bytes, VulkanBufferMemory memory = VulkanBufferMemory::Device) {
        checkBufferSize(bytes);
        auto result = device.createBuffer(bytes, memory);
        ++statistics.bufferAllocations;
        statistics.bufferBytes += bytes;
        return result;
    }

    StorageLayout layout(ProjectionView::Shape shape, std::size_t planes, std::size_t maxDepth = 0,
                         bool volume = false) const {
        if (!shape[0] || !shape[1] || !planes) {
            throw InvalidArgument("Vulkan tensor dimensions must be positive");
        }
        const auto plane = checkedProduct(shape[0], shape[1], sizeof(float));
        const auto bytes = checkedProduct(plane, planes);
        if (bytes > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
            throw InvalidArgument("Vulkan tensor exceeds addressable range");
        }

        const auto &info = device.deviceInfo();
        const auto alignment = static_cast<std::size_t>(info.storageOffsetAlignment);
        const auto stride = planes == 1 ? plane : checkedProduct(1 + (plane - 1) / alignment, alignment);
        const auto limit =
            std::min<std::uint64_t>({ kBlockBytes, info.maxAllocationBytes, info.maxStorageBufferBytes });
        if (stride > limit) {
            throw InvalidArgument("Vulkan plane requires " + std::to_string(stride) + " bytes, block limit is "
                                  + std::to_string(limit));
        }
        const auto depth = std::min({ planes, maxDepth ? maxDepth : planes, static_cast<std::size_t>(limit / stride) });
        const auto count = 1 + (planes - 1) / depth;
        if (volume && count > kVolumeBlocks) {
            throw InvalidArgument("Volume requires " + std::to_string(bytes) + " bytes in " + std::to_string(count)
                                  + " blocks, descriptor array holds " + std::to_string(kVolumeBlocks)
                                  + " blocks of up to " + std::to_string(depth * stride) + " bytes");
        }
        return { plane, stride, depth, count, checkedProduct(stride, planes) };
    }

    template <std::size_t Rank>
    TensorView<float, Rank> allocate(std::array<std::size_t, Rank> shape, std::size_t maxDepth, bool volume = false) {
        const auto planes = Rank == 3 ? shape[2] : std::size_t{ 1 };
        const auto plan = layout({ shape[0], shape[1] }, planes, maxDepth, volume);
        auto storage =
            std::make_shared<VulkanStorage>(context, plan.plane * planes, plan.plane, plan.stride, plan.depth);
        storage->blocks.reserve(plan.blocks);
        for (std::size_t first = 0; first < planes; first += plan.depth) {
            storage->blocks.push_back(buffer(plan.stride * std::min(plan.depth, planes - first)));
        }
        return TensorView<float, Rank>(std::move(storage), 0, shape);
    }

    template <typename T, std::size_t Rank>
    const VulkanStorage &storage(const TensorView<T, Rank> &view) const {
        if (!view.storage_ || view.context() != context || view.storage_->context() != context) {
            throw InvalidArgument("Vulkan tensor belongs to another execution context");
        }
        const auto *store = dynamic_cast<const VulkanStorage *>(view.storage_.get());
        const auto offset = view.byteOffset_;
        if (!store || offset % store->planeBytes || offset > store->sizeBytes()
            || view.viewSizeBytes() > store->sizeBytes() - offset) {
            throw InvalidArgument("Invalid Vulkan tensor range");
        }
        return *store;
    }

    VulkanComputeBuffer projection(ConstProjectionView view, ProjectionView::Shape expected) const {
        if (view.shape() != expected) {
            throw InvalidArgument("Vulkan projection shape mismatch");
        }
        return storage(view).slice(view.byteOffset_);
    }

    // Reuse one staging allocation even when the logical tensor exceeds the
    // maximum single allocation. Host spans are packed, including on readback.
    template <typename T, typename Host, std::size_t Rank>
    void transfer(const TensorView<T, Rank> &view, std::span<Host> host,
                  const VulkanComputeBuffer *workspace = nullptr) {
        constexpr bool upload = std::is_const_v<Host>;
        const auto &store = storage(view);
        if (host.size() != view.viewSizeBytes() / sizeof(float)) {
            throw InvalidArgument("Vulkan transfer size does not match tensor");
        }
        const auto first = Rank == 2 ? store.slice(view.byteOffset_) : store.blocks.front();
        const std::size_t count = Rank == 2 ? 1 : store.blocks.size();
        const auto stride = Rank == 2 ? store.planeBytes : store.strideBytes;
        const auto staging =
            workspace ? *workspace
                      : buffer(first.size(), upload ? VulkanBufferMemory::Upload : VulkanBufferMemory::Readback);
        const auto capacity = staging.size() / stride * stride;
        if (!capacity) {
            throw InvalidArgument("Vulkan staging buffer must hold at least one aligned plane");
        }
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto &block = i == 0 ? first : store.blocks[i];
            // A large sinogram may need several uploads per storage block.
            for (std::size_t base = 0; base < block.size(); base += capacity) {
                const auto bytes = std::min(capacity, block.size() - base);
                if constexpr (!upload) {
                    batch().copy(block, staging, bytes, base);
                    synchronize();
                }
                const bool packed = stride == store.planeBytes;
                const auto chunk = packed ? bytes : store.planeBytes;
                for (std::size_t offset = 0; offset < bytes; offset += packed ? bytes : stride) {
                    const auto plane = host.subspan(cursor, chunk / sizeof(float));
                    if constexpr (upload) {
                        staging.write(std::as_bytes(plane), offset);
                    } else {
                        staging.read(std::as_writable_bytes(plane), offset);
                    }
                    cursor += plane.size();
                }
                if constexpr (upload) {
                    batch().copy(staging, block, bytes, 0, base);
                    synchronize();
                }
                statistics.transferBytes += bytes;
            }
        }
    }
};

}  // namespace detail

VulkanExecutionSession::VulkanExecutionSession(std::filesystem::path kernelDirectory, int deviceIndex)
    : state_(std::make_shared<detail::VulkanExecutionState>(ExecutionContext(),
                                                            std::move(kernelDirectory), deviceIndex)) {
}

const ExecutionContext &VulkanExecutionSession::context() const noexcept {
    return state_->context;
}

const VulkanDeviceInfo &VulkanExecutionSession::deviceInfo() const {
    return state_->device.deviceInfo();
}

ExecutionStatistics VulkanExecutionSession::statistics() const noexcept {
    return state_->statistics;
}

ProjectionView VulkanExecutionSession::allocateProjection(ProjectionView::Shape shape) {
    return state_->allocate(shape, 1);
}

VolumeView VulkanExecutionSession::allocateSinogram(VolumeView::Shape shape, std::size_t maxBlockDepth) {
    return state_->allocate(shape, maxBlockDepth);
}

VolumeView VulkanExecutionSession::allocateVolume(VolumeView::Shape shape, std::size_t maxBlockDepth) {
    return state_->allocate(shape, maxBlockDepth, true);
}

void VulkanExecutionSession::upload(std::span<const float> input, ProjectionView destination) {
    state_->transfer(destination, input);
}

void VulkanExecutionSession::upload(std::span<const float> input, VolumeView destination) {
    state_->transfer(destination, input);
}

void VulkanExecutionSession::download(ConstProjectionView source, std::span<float> output) {
    state_->transfer(source, output);
}

void VulkanExecutionSession::download(ConstVolumeView source, std::span<float> output) {
    state_->transfer(source, output);
}

void VulkanExecutionSession::zero(VolumeView volume) {
    for (const auto &block : state_->storage(volume).blocks) {
        state_->batch().fill(block);
    }
}

void VulkanExecutionSession::synchronize() {
    state_->synchronize();
}

namespace {

struct FdkShapes {
    ProjectionView::Shape detector;
    ProjectionView::Shape padded;
    VolumeView::Shape volume;

    explicit FdkShapes(const Geometry &geometry) {
        const auto length = detail::validateFdkGeometry(geometry);
        detector = { static_cast<std::size_t>(geometry.detSize.x), static_cast<std::size_t>(geometry.detSize.y) };
        padded = { length, detector[1] };
        volume = { static_cast<std::size_t>(geometry.volSize.x), static_cast<std::size_t>(geometry.volSize.y),
                   static_cast<std::size_t>(geometry.volSize.z) };
        if (detail::checkedProduct(length, detector[1]) > std::numeric_limits<int>::max()) {
            throw InvalidArgument("Vulkan FDK padded detector exceeds 32-bit indexing");
        }
    }
};

std::array<std::uint32_t, 3> groups(ProjectionView::Shape shape, std::size_t depth = 1) {
    return { static_cast<std::uint32_t>((shape[0] + 15) / 16), static_cast<std::uint32_t>((shape[1] + 15) / 16),
             static_cast<std::uint32_t>(depth) };
}

}  // namespace

VulkanFdkMemory VulkanExecutionSession::estimateFdkMemory(const Geometry &geometry, std::size_t projections) const {
    const FdkShapes shapes(geometry);
    if (!projections || projections > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw InvalidArgument("Vulkan FDK requires a supported positive view count");
    }
    const auto [x, y, z] = shapes.volume;
    const auto &info = state_->device.deviceInfo();
    for (const auto &dispatch : { groups(shapes.padded), groups({ x, y }, z) }) {
        for (std::size_t i = 0; i < dispatch.size(); ++i) {
            if (dispatch[i] > info.maxWorkGroupCount[i]) {
                throw InvalidArgument("Vulkan FDK dispatch requires " + std::to_string(dispatch[i])
                                      + " groups along axis " + std::to_string(i) + ", limit is "
                                      + std::to_string(info.maxWorkGroupCount[i]));
            }
        }
    }
    const auto input = state_->layout(shapes.detector, projections);
    const auto output = state_->layout({ x, y }, z, 0, true);
    const auto padded = state_->layout(shapes.padded, 1);
    const auto response = state_->layout({ shapes.padded[0] / 2 + 1, 1 }, 1);
    const auto spectrum = detail::checkedProduct(2, response.bytes, shapes.padded[1]);
    state_->checkBufferSize(spectrum);
    // Weights, filtered projection, padded rows, packed FFT scratch, spectrum, response and dummy.
    const auto workspace =
        sumBytes({ input.plane, input.plane, padded.bytes, padded.bytes, spectrum, response.bytes, sizeof(float) });
    // Bound staging by one output block or one detector plane, whichever is
    // larger. The preloaded sinogram never needs a second full-size copy.
    const auto staging = std::max(input.stride, output.stride * output.depth);
    const auto peak = sumBytes({ input.bytes, output.bytes, workspace, staging });
    const auto resident = peak - staging;
    if (resident > info.deviceLocalHeapBytes) {
        throw InvalidArgument("Vulkan FDK requires " + std::to_string(resident) + " device bytes, local heaps total "
                              + std::to_string(info.deviceLocalHeapBytes) + " bytes");
    }
    return { input.bytes, output.bytes, workspace, staging, peak, output.blocks, output.depth };
}

VolumeF32 VulkanExecutionSession::reconstructFdk(const VolumeF32 &sinogram, const Geometry &geometry, RampFilter filter,
                                                 VulkanFdkStatistics *report) {
    detail::validateRampFilter(filter);
    detail::validateFdkSinogram(sinogram, geometry);
    const auto memory = estimateFdkMemory(geometry, sinogram.size<2>());
    // Finish unrelated work before measuring this call. The operators and their
    // immutable parameters are created once and shared by all views.
    synchronize();
    const auto before = statistics();
    const auto waits = state_->hostWaits;
    const auto baseline = report ? state_->device.allocationBytes() : 0;
    VulkanWeightAndPad weight(*this, geometry);
    VulkanProjectionFilter projectionFilter(*this, geometry, filter);
    VulkanFdkBackprojection backprojection(*this, geometry);
    const auto w = sinogram.size<0>(), h = sinogram.size<1>();
    auto projections = allocateSinogram({ w, h, sinogram.size<2>() });
    auto padded = allocateProjection({ weight.paddedWidth(), h });
    auto filtered = allocateProjection({ w, h });
    const auto size = geometry.volSize;
    auto volume = allocateVolume(
        { static_cast<std::size_t>(size.x), static_cast<std::size_t>(size.y), static_cast<std::size_t>(size.z) });
    // A random-access mapped buffer supports both writes and reads. Allocate
    // it up front so readback capacity is guaranteed before recording the loop.
    const auto staging = state_->buffer(memory.stagingBytes, VulkanBufferMemory::Readback);
    const auto peak = report ? state_->device.allocationBytes() - baseline : 0;
    VolumeF32 output;
    try {
        output.resize(size.x, size.y, size.z);
    } catch (const std::bad_alloc &) {
        throw Error("Vulkan FDK host output requires "
                    + std::to_string(detail::checkedProduct(size.x, size.y, size.z, sizeof(float))) + " bytes");
    }
    try {
        state_->transfer(projections, sinogram.elements(), &staging);
        zero(volume);
        const auto start = statistics();
        const auto startWaits = state_->hostWaits;
        const auto views = sinogram.size<2>();
        ProgressBar progress(static_cast<int>(views));
        progress.setDescription("RECON: ");
        std::optional<VulkanComputeBatch> previous;
        const auto completePrevious = [&] {
            if (previous) {
                previous->wait();
                ++state_->hostWaits;
                previous.reset();
                // ProgressBar clamps the last increment to the remaining views.
                progress.step(static_cast<int>(kViewsPerBatch));
            }
        };
        for (std::size_t first = 0; first < views; first += kViewsPerBatch) {
            detail::executeFdk(projections, first, std::min(first + kViewsPerBatch, views), padded, filtered,
                               volume, weight, projectionFilter, backprojection);
            // Submit before waiting so the queue can start the next batch immediately.
            // The same-queue barriers order all accesses to the shared workspace and volume.
            state_->pending->submit();
            completePrevious();
            previous = std::exchange(state_->pending, std::nullopt);
        }
        completePrevious();
        const auto end = statistics();
        const auto endWaits = state_->hostWaits;
        state_->transfer(volume, output.elements(), &staging);
        if (report) {
            const auto after = statistics();
            *report = { .memory = memory,
                        .peakAllocationBytes = peak,
                        .bufferAllocations = after.bufferAllocations - before.bufferAllocations,
                        .uploadBytes = start.transferBytes - before.transferBytes,
                        .readbackBytes = after.transferBytes - end.transferBytes,
                        .hostWaits = state_->hostWaits - waits,
                        .loopBufferAllocations = end.bufferAllocations - start.bufferAllocations,
                        .loopTransferBytes = end.transferBytes - start.transferBytes,
                        .loopHostWaits = endWaits - startWaits };
        }
    } catch (...) {
        // Do not allow a later session operation to submit a partially recorded reconstruction.
        state_->pending.reset();
        throw;
    }
    return output;
}

struct VulkanWeightAndPad::Impl {
    std::shared_ptr<detail::VulkanExecutionState> state;
    FdkShapes shapes;
    SlangSpirvKernel weight;

    Impl(VulkanExecutionSession &session, const Geometry &geometry)
        : state(session.state_)
        , shapes(geometry)
        , weight(state->device, state->directory, "weightAndPadKernel") {
        auto weights = session.allocateProjection(shapes.detector);
        session.upload(makeCosineWeights(geometry, shapes.detector[0], shapes.detector[1]), weights);
        weight.setBuffer("weights", state->projection(weights, shapes.detector));
        weight.setUniform("detWidth", geometry.detSize.x);
        weight.setUniform("detHeight", geometry.detSize.y);
        weight.setUniform("nPad", static_cast<int>(shapes.padded[0]));
    }
};

VulkanWeightAndPad::VulkanWeightAndPad(VulkanExecutionSession &session, const Geometry &geometry)
    : impl_(std::make_unique<Impl>(session, geometry)) {
}

VulkanWeightAndPad::~VulkanWeightAndPad() = default;

std::size_t VulkanWeightAndPad::paddedWidth() const noexcept {
    return impl_->shapes.padded[0];
}

void VulkanWeightAndPad::apply(ConstProjectionView projection, ProjectionView padded) const {
    auto &op = *impl_;
    const auto input = op.state->projection(projection, op.shapes.detector);
    const auto output = op.state->projection(padded, op.shapes.padded);
    if (projection.overlaps(padded)) {
        throw InvalidArgument("Weighting requires distinct buffers");
    }
    op.weight.setBuffer("projection", input);
    op.weight.setBuffer("padded", output);
    op.weight.dispatch(op.state->batch(), groups(op.shapes.padded));
}

struct VulkanProjectionFilter::Impl {
    std::shared_ptr<detail::VulkanExecutionState> state;
    FdkShapes shapes;
    VulkanFftPlan fft;
    SlangSpirvKernel multiply;
    SlangSpirvKernel resolve;
    VulkanComputeBuffer spectrum;
    VulkanComputeBuffer workspace;

    Impl(VulkanExecutionSession &session, const Geometry &geometry, RampFilter filter)
        : state(session.state_)
        , shapes(geometry)
        , fft(state->device, state->directory, static_cast<int>(shapes.padded[0]), geometry.detSize.y)
        , multiply(state->device, state->directory, "applyFilterKernel")
        , resolve(state->device, state->directory, "resolveFilteredKernel")
        , spectrum(state->buffer(fft.spectrumBytes()))
        , workspace(state->buffer(fft.workspaceBytes())) {
        const auto length = shapes.padded[0];
        const double pitch = geometry.pixSize.x * geometry.sod / geometry.sdd;
        auto coefficients = makeRampResponse(length, pitch, filter);
        for (auto &value : coefficients) {
            value /= static_cast<float>(length);
        }
        auto response = session.allocateProjection({ coefficients.size(), 1 });
        session.upload(coefficients, response);
        multiply.setBuffer("spectrum", spectrum);
        multiply.setBuffer("response", state->projection(response, response.shape()));
        multiply.setUniform("nFreq", static_cast<int>(coefficients.size()));
        multiply.setUniform("detHeight", geometry.detSize.y);
        resolve.setUniform("length", static_cast<int>(length));
        resolve.setUniform("detWidth", geometry.detSize.x);
        resolve.setUniform("detHeight", geometry.detSize.y);
    }
};

VulkanProjectionFilter::VulkanProjectionFilter(VulkanExecutionSession &session, const Geometry &geometry,
                                               RampFilter filter) {
    detail::validateRampFilter(filter);
    impl_ = std::make_unique<Impl>(session, geometry, filter);
}

VulkanProjectionFilter::~VulkanProjectionFilter() = default;

void VulkanProjectionFilter::apply(ProjectionView padded, ProjectionView filtered) {
    auto &op = *impl_;
    const auto input = op.state->projection(padded, op.shapes.padded);
    const auto output = op.state->projection(filtered, op.shapes.detector);
    if (padded.overlaps(filtered)) {
        throw InvalidArgument("Filtering requires distinct buffers");
    }
    op.resolve.setBuffer("padded", input);
    op.resolve.setBuffer("filtered", output);
    auto &batch = op.state->batch();
    op.fft.r2c(batch, input, op.spectrum, op.workspace);
    op.multiply.dispatch(batch, groups({ op.shapes.padded[0] / 2 + 1, op.shapes.padded[1] }));
    op.fft.c2r(batch, op.spectrum, input);
    op.resolve.dispatch(batch, groups(op.shapes.detector));
}

struct VulkanFdkBackprojection::Impl {
    std::shared_ptr<detail::VulkanExecutionState> state;
    FdkShapes shapes;
    SlangSpirvKernel back;
    VulkanComputeBuffer dummy;
    std::vector<VulkanComputeBuffer> descriptors;

    Impl(VulkanExecutionSession &session, const Geometry &geometry)
        : state(session.state_)
        , shapes(geometry)
        , back(state->device, state->directory, "backProjectionBlocksKernel")
        , dummy(state->buffer(sizeof(float)))
        , descriptors(kVolumeBlocks, dummy) {
        const std::int32_t detector[] = { geometry.detSize.x, geometry.detSize.y };
        const float pixel[] = { geometry.pixSize.x, geometry.pixSize.y };
        const std::int32_t volume[] = { geometry.volSize.x, geometry.volSize.y, geometry.volSize.z };
        back.setUniform("detWidth", geometry.detSize.x);
        back.setUniform("detHeight", geometry.detSize.y);
        back.setUniform("geometry.detSize", detector);
        back.setUniform("geometry.pixSize", pixel);
        back.setUniform("geometry.volSize", volume);
        back.setUniform("geometry.sod", geometry.sod);
        back.setUniform("geometry.sdd", geometry.sdd);
    }
};

VulkanFdkBackprojection::VulkanFdkBackprojection(VulkanExecutionSession &session, const Geometry &geometry)
    : impl_(std::make_unique<Impl>(session, geometry)) {
}

VulkanFdkBackprojection::~VulkanFdkBackprojection() = default;

void VulkanFdkBackprojection::accumulate(ConstProjectionView filtered, VolumeView volume, float theta,
                                         float scale) const {
    auto &op = *impl_;
    const auto input = op.state->projection(filtered, op.shapes.detector);
    const auto &output = op.state->storage(volume);
    if (volume.shape() != op.shapes.volume || output.blocks.size() > kVolumeBlocks || filtered.overlaps(volume)
        || !std::isfinite(theta) || !std::isfinite(scale)) {
        throw InvalidArgument("Invalid Vulkan FDK volume, angle or scale");
    }
    // Populate every descriptor without requiring partially bound arrays.
    auto end = std::copy(output.blocks.begin(), output.blocks.end(), op.descriptors.begin());
    std::fill(end, op.descriptors.end(), op.dummy);
    op.back.setBuffer("filtered", input);
    op.back.setBufferArray("volume", op.descriptors);
    op.back.setUniform("blockDepth", static_cast<std::uint32_t>(output.blockDepth));
    op.back.setUniform("sliceStride", static_cast<std::uint32_t>(output.strideBytes / sizeof(float)));
    op.back.setUniform("rotation", viewRotation(theta));
    op.back.setUniform("scale", scale);
    const auto [x, y, z] = op.shapes.volume;
    op.back.dispatch(op.state->batch(), groups({ x, y }, z));
}

struct VulkanSiddonProjector::Impl {
    std::shared_ptr<detail::VulkanExecutionState> state;
    ProjectionView::Shape detector;
    VolumeView::Shape volume;
    SlangSpirvKernel trace;

    Impl(VulkanExecutionSession &session, const Geometry &geometry)
        : state(session.state_)
        , trace(state->device, state->directory, "siddonKernel") {
        const auto &d = geometry.detSize;
        const auto &v = geometry.volSize;
        const auto &p = geometry.pixSize;
        const auto positive = [](float value) { return std::isfinite(value) && value > 0.0f; };
        if (d.x <= 0 || d.y <= 0 || v.x <= 0 || v.y <= 0 || v.z <= 0 || !positive(p.x) || !positive(p.y)
            || !positive(geometry.sod) || !positive(geometry.sdd)) {
            throw InvalidArgument("Siddon requires positive dimensions and finite positive pitches and distances");
        }
        // Half-pixel centers and successive voxel faces must remain distinct in FP32.
        if (std::max(d.x, d.y) > (1 << 23) || std::max({ v.x, v.y, v.z }) > (1 << 24)) {
            throw InvalidArgument("Siddon grid exceeds float32 coordinate precision");
        }
        detector = { static_cast<std::size_t>(d.x), static_cast<std::size_t>(d.y) };
        volume = { static_cast<std::size_t>(v.x), static_cast<std::size_t>(v.y), static_cast<std::size_t>(v.z) };
        state->layout(detector, 1);
        state->layout({ volume[0], volume[1] }, volume[2], 0, true);
        const auto dispatch = groups(detector);
        const auto &limits = state->device.deviceInfo().maxWorkGroupCount;
        if (dispatch[0] > limits[0] || dispatch[1] > limits[1]) {
            throw InvalidArgument("Siddon detector exceeds device dispatch limits");
        }

        // Same isotropic voxel spacing as vox2pix. Distances and projected
        // pixel pitches in the shader are relative to this spacing.
        const double step = static_cast<double>(v.x) / d.x;
        const double spacing = static_cast<double>(p.x) * geometry.sod / geometry.sdd / step;
        const float pixelStep[] = { static_cast<float>(step), static_cast<float>(step * p.y / p.x) };
        const auto source = static_cast<float>(geometry.sod / spacing);
        const auto detectorDistance = static_cast<float>((static_cast<double>(geometry.sdd) - geometry.sod) / spacing);
        const double slope = std::hypot(double(d.x) * p.x, double(d.y) * p.y) / (2.0 * geometry.sdd);
        if (!positive(static_cast<float>(spacing)) || !positive(pixelStep[1]) || !positive(source)
            || !std::isfinite(detectorDistance) || !std::isfinite(pixelStep[1] * d.y)
            || slope * slope > std::numeric_limits<float>::max()
            || !positive(static_cast<float>(spacing * std::hypot(1.0, slope)))) {
            throw InvalidArgument("Siddon ray geometry exceeds float32 range");
        }
        const std::int32_t detSize[] = { d.x, d.y };
        const std::int32_t volSize[] = { v.x, v.y, v.z };
        trace.setUniform("detSize", detSize);
        trace.setUniform("volSize", volSize);
        trace.setUniform("pixelStep", pixelStep);
        trace.setUniform("spacing", static_cast<float>(spacing));
        trace.setUniform("sourceDistance", source);
        trace.setUniform("detectorDistance", detectorDistance);
    }

    void apply(ConstVolumeView voxels, ConstProjectionView pixels, float theta, bool adjoint) {
        const auto &storage = state->storage(voxels);
        const auto projection = state->projection(pixels, detector);
        if (voxels.shape() != volume || voxels.overlaps(pixels) || !std::isfinite(theta)) {
            throw InvalidArgument("Invalid Siddon volume, overlapping buffers or non-finite angle");
        }
        trace.setUniform("rotation", viewRotation(theta));
        trace.setUniform("adjoint", adjoint ? 1 : 0);
        trace.setUniform("sliceStride", static_cast<std::uint32_t>(storage.strideBytes / sizeof(float)));
        trace.setBuffer("projection", projection);
        // Rays can occupy different blocks within a workgroup. Binding one
        // block per dispatch avoids non-uniform descriptor indexing.
        std::size_t first = 0;
        for (const auto &block : storage.blocks) {
            const auto end = std::min(volume[2], first + storage.blockDepth);
            trace.setBuffer("volume", block);
            trace.setUniform("firstZ", static_cast<int>(first));
            trace.setUniform("endZ", static_cast<int>(end));
            trace.dispatch(state->batch(), groups(detector));
            first = end;
        }
    }
};

VulkanSiddonProjector::VulkanSiddonProjector(VulkanExecutionSession &session, const Geometry &geometry)
    : impl_(std::make_unique<Impl>(session, geometry)) {
}

VulkanSiddonProjector::~VulkanSiddonProjector() = default;

void VulkanSiddonProjector::project(ConstVolumeView volume, ProjectionView projection, float theta) const {
    impl_->apply(volume, projection, theta, false);
}

void VulkanSiddonProjector::adjointAdd(ConstProjectionView projection, VolumeView volume, float theta) const {
    impl_->apply(volume, projection, theta, true);
}

}  // namespace libcbct
