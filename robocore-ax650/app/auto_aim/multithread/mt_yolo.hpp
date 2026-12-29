#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <exception>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>

#include "../yolo.hpp"
#include "tools/thread_safe_queue.hpp"

namespace app::auto_aim {

// 仿真适配的逐帧测量；默认值不影响既有相机和离线调用方。
struct DetectionTelemetry {
    std::uint32_t frame_id = 0;
    double sensor_ms = 0;
    double detector_ms = 0;
    double npu_ms = 0;
    double npu_input_ms = 0;
    double npu_output_ms = 0;
    std::uint64_t npu_calls = 0;
    double classifier_ms = 0;
    std::uint64_t classifier_calls = 0;
    double classifier_npu_ms = 0;
    std::uint64_t classifier_npu_calls = 0;
    std::uint64_t classifier_npu_total = 0;
    bool npu_ok = false;
};

struct DetectionFrame {
    std::list<Armor> armors;
    cv::Mat image;
    std::chrono::steady_clock::time_point timestamp{};
    std::uint64_t session = 0;
    DetectionTelemetry telemetry;
};

// 推理对象只由工作线程访问。输入/输出有界，帧始终携带采集时间和自瞄会话。
// 关闭会唤醒等待者；工作线程异常由 push/pop/wait_pop 转交给调用方。
class MultiThreadYOLO {
  public:
    explicit MultiThreadYOLO(const std::string& config_path, bool debug = false);
    MultiThreadYOLO(const YoloConfig& config, const ClassifierConfig& classifier,
                    bool debug = false);
    ~MultiThreadYOLO();

    // 图像缓冲区交给推理线程读取；结果返回前，调用方不得通过其他 Mat 别名修改像素。
    bool push(cv::Mat image, std::chrono::steady_clock::time_point timestamp,
              std::uint64_t session = 0, DetectionTelemetry telemetry = {});
    DetectionFrame pop();
    std::optional<DetectionFrame> wait_pop(std::stop_token stop);
    bool empty();
    void stop();

  private:
    struct InputFrame {
        cv::Mat image;
        std::chrono::steady_clock::time_point timestamp;
        std::uint64_t session;
        DetectionTelemetry telemetry;
    };
    // 预处理线程完成后交给推理线程：缩放已经完成，推理线程可以立刻做 NPU/后处理。
    struct PreparedFrame {
        PreparedYoloInput prepared;
        std::chrono::steady_clock::time_point timestamp;
        std::uint64_t session = 0;
        DetectionTelemetry telemetry;
        double prepare_ms = 0;
    };
    explicit MultiThreadYOLO(const VisionConfig& config, bool debug);
    void worker(std::stop_token stop);
    void preprocess_worker(std::stop_token stop);
    void check_error();

    YOLO yolo_;
    tools::ThreadSafeQueue<InputFrame, true> input_{2};
    tools::ThreadSafeQueue<PreparedFrame, true> prepared_{2};
    tools::ThreadSafeQueue<DetectionFrame, true> output_{2};
    std::mutex error_mutex_;
    std::exception_ptr error_;
    std::jthread thread_;
    std::jthread preprocess_thread_;
};

} // namespace app::auto_aim
