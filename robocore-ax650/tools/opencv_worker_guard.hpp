#pragma once

#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace tools {
namespace detail {
struct OpenCVWorkerGate {
    std::mutex mutex;
    std::condition_variable changed;
    std::uint64_t next_ticket = 0;
    std::uint64_t serving_ticket = 0;
    bool busy = false;
};

inline OpenCVWorkerGate& opencv_worker_gate() {
    static OpenCVWorkerGate gate;
    return gate;
}

inline bool opencv_worker_gate_enabled() {
    static const bool enabled = [] {
        const char* setting = std::getenv("AX650_CV_SERIALIZE");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    return enabled;
}
} // namespace detail

// 只包围短 OpenCV 像素操作；不得持有此守卫进行 NPU、串口、求解或 GUI 事件等待。
// 默认关闭。启用后视觉工作按 FIFO 排队，避免 std::mutex 连续重入造成饥饿。
class OpenCVWorkerGuard {
  public:
    enum class Policy { Wait, Try };

    explicit OpenCVWorkerGuard(Policy policy = Policy::Wait) {
        if (!detail::opencv_worker_gate_enabled()) {
            permitted_ = true;
            return;
        }
        auto& gate = detail::opencv_worker_gate();
        std::unique_lock<std::mutex> lock(gate.mutex);
        if (policy == Policy::Try) {
            // 显示只在空闲且没有排队视觉工作时进入，不能插队或延迟控制链路。
            if (gate.busy || gate.next_ticket != gate.serving_ticket)
                return;
            ++gate.next_ticket;
        } else {
            const auto ticket = gate.next_ticket++;
            gate.changed.wait(lock, [&] {
                return !gate.busy && ticket == gate.serving_ticket;
            });
        }
        gate.busy = true;
        acquired_ = true;
        permitted_ = true;
    }

    ~OpenCVWorkerGuard() {
        if (!acquired_)
            return;
        auto& gate = detail::opencv_worker_gate();
        {
            std::lock_guard<std::mutex> lock(gate.mutex);
            gate.busy = false;
            ++gate.serving_ticket;
        }
        gate.changed.notify_all();
    }

    OpenCVWorkerGuard(const OpenCVWorkerGuard&) = delete;
    OpenCVWorkerGuard& operator=(const OpenCVWorkerGuard&) = delete;
    OpenCVWorkerGuard(OpenCVWorkerGuard&&) = delete;
    OpenCVWorkerGuard& operator=(OpenCVWorkerGuard&&) = delete;
    explicit operator bool() const { return permitted_; }

  private:
    bool acquired_ = false;
    bool permitted_ = false;
};
} // namespace tools
