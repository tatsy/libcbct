#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <type_traits>

#include "Utils/CheckedSize.h"
#include "BufferStorage.h"
#include "ExecutionContext.h"

namespace libcbct {

namespace detail {
struct VulkanExecutionState;
}

template <typename T, std::size_t Rank>
concept TensorConcept =
    (Rank == 2 || Rank == 3)
    && (std::is_same_v<std::remove_const_t<T>, float> || std::is_same_v<std::remove_const_t<T>, std::complex<float>>);

/**
 * @brief Contiguous x-fastest tensors. Rank 2 is [x,y]; rank 3 is [x,y,z/view].
 * @details Views retain device storage. Offsets are logical. The session
 * maps them to physical buffer ranges.
 */
template <typename T, std::size_t Rank>
    requires(TensorConcept<T, Rank>)
class TensorView {
public:
    using Shape = std::array<std::size_t, Rank>;

    template <typename U>
        requires(std::is_const_v<T> && std::is_same_v<U, std::remove_const_t<T>>)
    TensorView(const TensorView<U, Rank> &other)
        : storage_(other.storage_)
        , byteOffset_(other.byteOffset_)
        , shape_(other.shape_)
        , context_(other.context_) {
    }

    const Shape &shape() const noexcept {
        return shape_;
    }
    const ExecutionContext &context() const noexcept {
        return context_;
    }
    BufferLayout layout() const noexcept {
        return BufferLayout::XContiguous;
    }
    BufferScalar scalar() const noexcept {
        return std::is_same_v<std::remove_const_t<T>, float> ? BufferScalar::Float32 : BufferScalar::Complex64;
    }
    TensorView<T, 2> slice(std::size_t index) const
        requires(Rank == 3)
    {
        if (index >= shape_[2]) {
            throw InvalidArgument("Tensor slice is out of range");
        }
        const auto sliceBytes = detail::checkedProduct(shape_[0], shape_[1], sizeof(T));
        const auto offset = byteOffset_ + index * sliceBytes;
        return TensorView<T, 2>(storage_, offset, { shape_[0], shape_[1] });
    }

    template <typename U, std::size_t OtherRank>
    bool overlaps(const TensorView<U, OtherRank> &other) const {
        const auto bytes = viewSizeBytes();
        const auto otherBytes = other.viewSizeBytes();
        if (storage_ == other.storage_) {
            // Shared storage can be compared without mapping device memory to the host.
            return byteOffset_ <= other.byteOffset_ ? other.byteOffset_ - byteOffset_ < bytes
                                                    : byteOffset_ - other.byteOffset_ < otherBytes;
        }
        // Device allocations have unique storage objects; their slices share that storage.
        return false;
    }

private:
    std::size_t viewSizeBytes() const {
        std::size_t count = 1;
        for (auto extent : shape_) {
            count = detail::checkedProduct(count, extent);
        }
        return detail::checkedProduct(count, sizeof(T));
    }

    TensorView(std::shared_ptr<detail::BufferStorage> storage, std::size_t byteOffset, Shape shape)
        : storage_(std::move(storage))
        , byteOffset_(byteOffset)
        , shape_(shape)
        , context_(storage_->context()) {
    }

    std::shared_ptr<detail::BufferStorage> storage_;
    std::size_t byteOffset_ = 0;
    Shape shape_;
    ExecutionContext context_;

    template <typename U, std::size_t OtherRank>
        requires(TensorConcept<U, OtherRank>)
    friend class TensorView;
    friend struct detail::VulkanExecutionState;
};

using ProjectionView = TensorView<float, 2>;
using ConstProjectionView = TensorView<const float, 2>;
using SpectrumView = TensorView<std::complex<float>, 2>;
using ConstSpectrumView = TensorView<const std::complex<float>, 2>;
using VolumeView = TensorView<float, 3>;
using ConstVolumeView = TensorView<const float, 3>;

struct ExecutionStatistics {
    // Explicit owned buffers only; excludes control blocks and FFT-library scratch.
    std::size_t bufferAllocations = 0;
    std::size_t bufferBytes = 0;
    std::size_t transferBytes = 0;
};

}  // namespace libcbct
