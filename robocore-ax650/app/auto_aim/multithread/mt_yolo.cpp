#include "mt_yolo.hpp"

#include <cstdlib>
#include <cstring>

#include "tools/logger.hpp"
#if defined(ROBOCORE_AX650)
#include "../ax650/engine.hpp"
#include "../ax650/profile.hpp"
#endif

namespace app::auto_aim {
namespace {
constexpr const char* MODULE = "MT_YOLO";
}

MultiThreadYOLO::MultiThreadYOLO(const std::string& config_path, bool debug)
    : MultiThreadYOLO(load_vision_config(config_path), debug) {}

MultiThreadYOLO::MultiThreadYOLO(const VisionConfig& config, bool debug)
    : MultiThreadYOLO(config.yolo, config.classifier, debug) {}

MultiThreadYOLO::MultiThreadYOLO(const YoloConfig& config, const ClassifierConfig& classifier,
                                 bool debug)
    : yolo_(config, classifier, debug), thread_([this](std::stop_token stop) { worker(stop); }),
      preprocess_thread_(
          [this](std::stop_token stop) { preprocess_worker(stop); }) {
    LOG_INFO(MODULE, "[MultiThreadYOLO] started.");
}

MultiThreadYOLO::~MultiThreadYOLO() {
    stop();
    if (thread_.joinable())
        thread_.join();
    if (preprocess_thread_.joinable())
        preprocess_thread_.join();
}

void MultiThreadYOLO::stop() {
    thread_.request_stop();
    preprocess_thread_.request_stop();
    input_.close();
    prepared_.close();
    output_.close();
}

bool MultiThreadYOLO::push(cv::Mat image, std::chrono::steady_clock::time_point timestamp,
                           std::uint64_t session, DetectionTelemetry telemetry) {
    check_error();
    return input_.push({std::move(image), timestamp, session, telemetry});
}

DetectionFrame MultiThreadYOLO::pop() {
    auto result = wait_pop({});
    if (!result)
        throw tools::QueueClosed();
    return std::move(*result);
}

std::optional<DetectionFrame> MultiThreadYOLO::wait_pop(std::stop_token stop) {
    check_error();
    auto result = output_.wait_pop(stop);
    check_error();
    return result;
}

bool MultiThreadYOLO::empty() {
    check_error();
    return output_.empty();
}

void MultiThreadYOLO::check_error() {
    std::lock_guard lock(error_mutex_);
    if (error_)
        std::rethrow_exception(error_);
}

void MultiThreadYOLO::preprocess_worker(std::stop_token stop) {
    try {
        while (auto frame = input_.wait_pop(stop)) {
            if (stop.stop_requested())
                break;
            if (frame->image.empty())
                continue;
            PreparedFrame prepared;
            const auto started = std::chrono::steady_clock::now();
            prepared.prepared = yolo_.prepare(frame->image, -1);
            prepared.prepare_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started)
                                      .count();
            prepared.timestamp = frame->timestamp;
            prepared.session = frame->session;
            prepared.telemetry = frame->telemetry;
            if (!prepared_.push(std::move(prepared)))
                break;
        }
    } catch (...) {
        {
            std::lock_guard lock(error_mutex_);
            if (!error_)
                error_ = std::current_exception();
        }
        input_.close();
        prepared_.close();
        output_.close();
    }
    prepared_.close();
}

void MultiThreadYOLO::worker(std::stop_token stop) {
    const char* profile_setting = std::getenv("AX650_PROFILE");
    const bool profile = profile_setting && std::strcmp(profile_setting, "1") == 0;
    auto profile_start = profile ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    std::uint64_t profile_frames = 0, profile_classifier_calls = 0;
    double detector_ms = 0, npu_ms = 0, input_ms = 0, output_ms = 0, classifier_ms = 0;
    try {
        while (auto frame = prepared_.wait_pop(stop)) {
            if (stop.stop_requested())
                break;
#if defined(ROBOCORE_AX650)
            ax650::classifier_ms = 0;
            ax650::classifier_calls = 0;
            ax650::classifier_npu_ms = 0;
            ax650::classifier_npu_calls = 0;
#endif
            const auto started = std::chrono::steady_clock::now();
            auto armors = yolo_.detect_prepared(frame->prepared);
            auto display_image = std::move(frame->prepared.image);
            const auto finished = std::chrono::steady_clock::now();
            frame->telemetry.detector_ms =
                frame->prepare_ms +
                std::chrono::duration<double, std::milli>(finished - started).count();
            static std::uint64_t processed_frames = 0;
            static std::uint64_t detected_armors = 0;
            ++processed_frames;
            detected_armors += armors.size();
#if defined(ROBOCORE_AX650)
            frame->telemetry.npu_ms = ax650::inference_sample.engine_ms;
            frame->telemetry.npu_input_ms = ax650::inference_sample.input_ms;
            frame->telemetry.npu_output_ms = ax650::inference_sample.output_ms;
            frame->telemetry.npu_calls = ax650::inference_sample.calls;
            frame->telemetry.npu_ok = ax650::inference_sample.success;
            frame->telemetry.classifier_ms = ax650::classifier_ms;
            frame->telemetry.classifier_calls = ax650::classifier_calls;
            frame->telemetry.classifier_npu_ms = ax650::classifier_npu_ms;
            frame->telemetry.classifier_npu_calls = ax650::classifier_npu_calls;
            frame->telemetry.classifier_npu_total = ax650::classifier_npu_total;
#endif
            if (profile) {
                ++profile_frames;
                detector_ms += frame->telemetry.detector_ms;
                npu_ms += frame->telemetry.npu_ms;
                input_ms += frame->telemetry.npu_input_ms;
                output_ms += frame->telemetry.npu_output_ms;
                classifier_ms += frame->telemetry.classifier_ms;
                profile_classifier_calls += frame->telemetry.classifier_calls;
                const auto elapsed = finished - profile_start;
                if (elapsed >= std::chrono::seconds(2)) {
                    const double seconds = std::chrono::duration<double>(elapsed).count();
                    const double count = static_cast<double>(profile_frames);
                    LOG_INFO(MODULE, "Detector profile frames={} detector_fps={:.2f} detector_mean_ms={:.3f} npu_mean_ms={:.3f} input_mean_ms={:.3f} output_mean_ms={:.3f} classifier_mean_ms={:.3f} classifier_calls={} busy_pct={:.1f}",
                             profile_frames, count / seconds, detector_ms / count,
                             npu_ms / count, input_ms / count, output_ms / count,
                             classifier_ms / count, profile_classifier_calls,
                             detector_ms / (seconds * 10.0));
                    profile_start = finished;
                    profile_frames = 0;
                    profile_classifier_calls = 0;
                    detector_ms = npu_ms = input_ms = output_ms = classifier_ms = 0;
                }
            }
            if (!output_.push({std::move(armors), std::move(display_image), frame->timestamp,
                               frame->session, frame->telemetry}))
                break;
        }
    } catch (...) {
        std::lock_guard lock(error_mutex_);
        if (!error_)
            error_ = std::current_exception();
    }
    // 包括失败路径：所有消费者都能结束等待，随后读取同一份异常状态。
    input_.close();
    prepared_.close();
    output_.close();
    LOG_INFO(MODULE, "[MultiThreadYOLO] stopped.");
}

} // namespace app::auto_aim
