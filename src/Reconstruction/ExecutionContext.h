#pragma once

#include <memory>

namespace libcbct {

enum class BufferLayout { XContiguous };
enum class BufferScalar { Float32, Complex64 };

// Views retain this identity independently of the Vulkan handles.
class ExecutionContext {
public:
    bool operator==(const ExecutionContext &) const = default;

private:
    struct Identity {};
    ExecutionContext() = default;
    std::shared_ptr<const Identity> identity_ = std::make_shared<Identity>();

    friend class VulkanExecutionSession;
};

}  // namespace libcbct
