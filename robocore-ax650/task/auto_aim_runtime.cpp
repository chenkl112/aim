#include "auto_aim_runtime.hpp"

#include "tools/opencv_worker_guard.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <utility>
#include <tuple>
#include <format>
#include <string>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "tools/logger.hpp"
#include "tools/periodic_loop.hpp"

namespace task {
namespace {
using Clock = app::auto_aim::TargetClock;
using namespace std::chrono_literals;
constexpr const char* MODULE = "AUTO_AIM_RUNTIME";
constexpr const char* DISPLAY_WINDOW = "AX650 AUTO AIM";

bool display_enabled() {
    const char* value = std::getenv("AX650_DISPLAY");
    return !value || std::string(value) != "0";
}

bool profiling_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("AX650_PROFILE");
        return value && std::string(value) == "1";
    }();
    return enabled;
}

struct StageTiming {
    std::uint64_t calls = 0;
    double sum_ms = 0;
    double max_ms = 0;

    void add(Clock::duration elapsed) {
        const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
        ++calls;
        sum_ms += ms;
        max_ms = std::max(max_ms, ms);
    }
    double mean_ms() const { return calls ? sum_ms / static_cast<double>(calls) : 0; }
};

bool vision_always_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("AX650_VISION_ALWAYS");
        return value && std::string(value) == "1";
    }();
    return enabled;
}
} // namespace

AutoAimRuntime::AutoAimRuntime(const app::auto_aim::AutoAimConfig& config,
                                     std::optional<Eigen::Quaterniond> fixed_orientation)
    : config_(config), display_enabled_(display_enabled()),
      fixed_orientation_(std::move(fixed_orientation)),
      gimbal_(fixed_orientation_ ? nullptr : std::make_unique<io::Gimbal>(config.gimbal)),
      camera_(config.camera), detector_(config.yolo, config.classifier), tracking_(config),
      planner_(config.planner) {
    if (fixed_orientation_) {
        const auto& q = *fixed_orientation_;
        if (!q.coeffs().allFinite() || std::abs(q.norm() - 1.0) > 1e-6)
            throw std::invalid_argument("Fixed camera quaternion must be finite and normalized");
        LOG_WARN(MODULE, "FIXED_CAMERA: full detection/classification/PnP/EKF/planning; "
                         "UART disabled, no measured gimbal feedback; fixed_q_wxyz={},{},{},{}",
                 q.w(), q.x(), q.y(), q.z());
    }
}

io::GimbalSnapshot AutoAimRuntime::runtime_snapshot() const {
    if (gimbal_)
        return gimbal_->snapshot();
    // 固定相机只借用 mode/session 做流程路由；不伪造反馈新鲜度或接收时间。
    io::GimbalSnapshot state;
    state.mode = io::GimbalMode::AUTO_AIM;
    state.session = 1;
    state.state.bullet_speed = config_.gimbal.bullet_speed;
    return state;
}

AutoAimRuntime::~AutoAimRuntime() {
    stop();
    join();
}

void AutoAimRuntime::stop() {
    stopping_.request_stop();
    camera_.stop();
    detector_.stop();
}

void AutoAimRuntime::join() {
    if (control_thread_.joinable())
        control_thread_.join();
    if (planning_thread_.joinable())
        planning_thread_.join();
    if (capture_thread_.joinable())
        capture_thread_.join();
    if (tracking_thread_.joinable())
        tracking_thread_.join();
    if (display_thread_.joinable())
        display_thread_.join();
}

void AutoAimRuntime::record_failure(const char* worker, std::exception_ptr error) {
    failed_ = true;
    stop();
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& failure) {
        LOG_ERROR(MODULE, "{} failed: {}", worker, failure.what());
    } catch (...) {
        LOG_ERROR(MODULE, "{} failed with an unknown exception", worker);
    }
}

int AutoAimRuntime::run(const std::atomic<bool>& interrupted) {
    interrupted_ = &interrupted;
    auto launch = [this](const char* name, auto method) {
        return std::jthread([this, name, method] {
            try {
                (this->*method)();
            } catch (...) {
                record_failure(name, std::current_exception());
            }
        });
    };
    capture_thread_ = launch("capture", &AutoAimRuntime::capture_loop);
    tracking_thread_ = launch("tracking", &AutoAimRuntime::tracking_loop);
    planning_thread_ = launch("planning", &AutoAimRuntime::planning_loop);
    control_thread_ = launch("control", &AutoAimRuntime::control_loop);
    if (display_enabled_)
        display_thread_ = launch("display", &AutoAimRuntime::display_loop);

    const auto token = stopping_.get_token();
    auto previous_mode = io::GimbalMode::IDLE;
    while (!token.stop_requested() && !interrupted.load(std::memory_order_relaxed)) {
        const auto feedback = runtime_snapshot();
        if (feedback.mode != previous_mode) {
            LOG_INFO(MODULE, "Switch to {}", (gimbal_ ? gimbal_->str(feedback.mode) : "FIXED_CAMERA"));
            previous_mode = feedback.mode;
        }
        tools::wait_until(token, Clock::now() + 10ms);
    }
    stop();
    join();
    if (gimbal_)
        gimbal_->send(io::Command{});
    return failed_ ? 1 : 0;
}

void AutoAimRuntime::capture_loop() {
    const auto token = stopping_.get_token();
    const bool profile = profiling_enabled();
    auto profile_start = profile ? Clock::now() : Clock::time_point{};
    StageTiming read_timing, push_timing;
    std::uint64_t profile_images = 0;
    while (!token.stop_requested()) {
        const auto feedback = runtime_snapshot();
        if (!vision_always_enabled() && feedback.mode != io::GimbalMode::AUTO_AIM) {
            tools::wait_until(token, Clock::now() + 10ms);
            continue;
        }
        cv::Mat image;
        Clock::time_point timestamp;
        const auto read_started = profile ? Clock::now() : Clock::time_point{};
        camera_.read(image, timestamp);
        const auto read_finished = profile ? Clock::now() : Clock::time_point{};
        if (profile)
            read_timing.add(read_finished - read_started);
        bool accepted = true;
        if (!image.empty()) {
            if (profile)
                ++profile_images;
            accepted = detector_.push(std::move(image), timestamp, feedback.session);
            if (profile)
                push_timing.add(Clock::now() - read_finished);
        }
        if (profile) {
            const auto now = Clock::now();
            const auto elapsed = now - profile_start;
            if (elapsed >= 2s) {
                const double seconds = std::chrono::duration<double>(elapsed).count();
                LOG_INFO(MODULE, "Capture consumer profile frames={} capture_read_fps={:.2f} read_wait_mean_ms={:.3f} push_mean_ms={:.3f}",
                         profile_images, static_cast<double>(profile_images) / seconds,
                         read_timing.mean_ms(), push_timing.mean_ms());
                profile_start = now;
                profile_images = 0;
                read_timing = {};
                push_timing = {};
            }
        }
        if (!accepted)
            break;
    }
}

void AutoAimRuntime::tracking_loop() {
    const auto token = stopping_.get_token();
    std::uint64_t session = 0;
    std::uint64_t generation = 0;
    std::uint64_t tracking_sequence = 0;
    std::uint64_t identity_session = 0;
    using TargetIdentity = std::tuple<app::auto_aim::ArmorName, app::auto_aim::ArmorType, int>;
    std::optional<TargetIdentity> identity;
    std::optional<Clock::time_point> last_tracking_timestamp;
    auto publish = [&](std::optional<app::auto_aim::TargetSnapshot> target,
                       std::uint64_t target_session) {
        if (target) {
            const TargetIdentity current{target->name, target->armor_type, target->armor_count};
            if (!identity || *identity != current || identity_session != target_session)
                ++generation;
            identity = current;
        } else {
            identity.reset();
        }
        identity_session = target_session;
        const auto published_sequence = ++tracking_sequence;
        latest_.publish({std::move(target), target_session, generation, published_sequence});
        tracking_ready_.notify(published_sequence);
    };
    const bool profile = profiling_enabled();
    auto profile_start = profile ? Clock::now() : Clock::time_point{};
    std::uint64_t profile_frames = 0;
    StageTiming pose_timing, tracking_timing, observed_tracking_timing, overlay_timing, age_timing;
    std::uint64_t display_sequence = 0;
    Clock::time_point inference_started{};
    auto report_profile = [&] {
        if (!profile)
            return;
        const auto now = Clock::now();
        const auto elapsed = now - profile_start;
        if (elapsed < 2s)
            return;
        const double seconds = std::chrono::duration<double>(elapsed).count();
        LOG_INFO(MODULE, "Tracking profile frames={} consumed_fps={:.2f} pose_wait_mean_ms={:.3f} pose_wait_max_ms={:.3f} tracking_mean_ms={:.3f} observed_tracking_mean_ms={:.3f} observed_tracking_max_ms={:.3f} observed_tracking_calls={} display_publish_mean_ms={:.3f} display_publish_max_ms={:.3f} image_age_mean_ms={:.3f} image_age_max_ms={:.3f}",
                 profile_frames, static_cast<double>(profile_frames) / seconds,
                 pose_timing.mean_ms(), pose_timing.max_ms, tracking_timing.mean_ms(),
                 observed_tracking_timing.mean_ms(), observed_tracking_timing.max_ms,
                 observed_tracking_timing.calls,
                 overlay_timing.mean_ms(), overlay_timing.max_ms,
                 age_timing.mean_ms(), age_timing.max_ms);
        profile_start = now;
        profile_frames = 0;
        pose_timing = {};
        tracking_timing = {};
        observed_tracking_timing = {};
        overlay_timing = {};
        age_timing = {};
    };
    auto publish_display = [&](const cv::Mat& image, const auto& armors, const auto& target,
                               const char* state, Clock::time_point image_timestamp) {
        if (!display_enabled_)
            return;
        const auto started = profile ? Clock::now() : Clock::time_point{};
        DisplayUpdate snapshot;
        snapshot.image = image;
        snapshot.armors = armors;
        snapshot.target = target;
        snapshot.tracker_state = state;
        snapshot.sequence = display_sequence;
        snapshot.inference_started = inference_started;
        snapshot.image_timestamp = image_timestamp;
        latest_display_.publish(std::move(snapshot));
        display_ready_event_.notify(display_sequence);
        if (profile)
            overlay_timing.add(Clock::now() - started);
    };
    while (auto frame = detector_.wait_pop(token)) {
        if (inference_started == Clock::time_point{})
            inference_started = Clock::now();
        ++display_sequence;
        if (profile) {
            ++profile_frames;
            // Age at dequeue separates queue/detection latency from tracking and GUI cost.
            age_timing.add(Clock::now() - frame->timestamp);
        }
        const auto feedback = runtime_snapshot();
        if (session != feedback.session) {
            tracking_.reset();
            session = feedback.session;
        }
        if (vision_always_enabled() && gimbal_) {
            // Benchmark mode has no gimbal pose, but still presents sampled frames.
            publish_display(frame->image, frame->armors, std::nullopt, "vision_only",
                            frame->timestamp);
            report_profile();
            continue;
        }
        if (feedback.mode != io::GimbalMode::AUTO_AIM || frame->session != session ||
            frame->timestamp < feedback.session_started) {
            publish(std::nullopt, session);
            publish_display(frame->image, frame->armors, std::nullopt, "inactive",
                            frame->timestamp);
            report_profile();
            continue;
        }
        Eigen::Quaterniond orientation;
        const auto pose_started = profile ? Clock::now() : Clock::time_point{};
        try {
            orientation = fixed_orientation_ ? *fixed_orientation_
                                             : gimbal_->q(frame->timestamp, token);
        } catch (const std::runtime_error&) {
            if (profile)
                pose_timing.add(Clock::now() - pose_started);
            tracking_.reset();
            publish(std::nullopt, session);
            publish_display(frame->image, frame->armors, std::nullopt, "pose_unavailable",
                            frame->timestamp);
            report_profile();
            continue;
        }
        const auto tracking_started = profile ? Clock::now() : Clock::time_point{};
        if (profile)
            pose_timing.add(tracking_started - pose_started);
        // Tracker 会在不递增或超过100ms的输入间隔后重建轨迹；同编号重建也换代。
        if (last_tracking_timestamp &&
            (frame->timestamp <= *last_tracking_timestamp ||
             app::auto_aim::target_time::seconds_between(frame->timestamp,
                                                        *last_tracking_timestamp) > 0.1))
            identity.reset();
        last_tracking_timestamp = frame->timestamp;
        auto target = tracking_.process(frame->armors, orientation, frame->timestamp);
        if (profile) {
            const auto elapsed = Clock::now() - tracking_started;
            tracking_timing.add(elapsed);
            if (target && target->observed)
                observed_tracking_timing.add(elapsed);
        }
        static std::uint64_t tracking_frames = 0;
        if ((++tracking_frames % 60) == 0) {
            const auto& diagnostics = tracking_.diagnostics();
            LOG_INFO(MODULE, "Tracking stats frames={} detections={} solved={} associated={} "
                             "state={} reason={} target_present={} pose_source={}",
                     tracking_frames, diagnostics.detections, diagnostics.solved,
                     diagnostics.associated, tracking_.state_name(), diagnostics.reason,
                     target.has_value(), gimbal_ ? "UART" : "FIXED_CAMERA");
        }
        publish(target, session);
        publish_display(frame->image, frame->armors, target, tracking_.state_name(),
                        frame->timestamp);
        report_profile();
    }
}

void AutoAimRuntime::display_loop() {
    const auto token = stopping_.get_token();
    const bool profile = profiling_enabled();
    auto report_started = Clock::now();
    std::uint64_t shown_sequence = 0;
    std::uint64_t displayed = 0, skipped = 0;
    StageTiming render_timing, age_timing;
    while (!token.stop_requested()) {
        // 每个新快照都立即显示；渲染跟不上时只取最新帧，不排队回放旧帧。
        const auto snapshot = latest_display_.read();
        if (snapshot.sequence == shown_sequence) {
            display_ready_event_.wait_until(token, shown_sequence,
                                            Clock::time_point::max());
            if (token.stop_requested())
                break;
            continue;
        }
        if (shown_sequence != 0 && snapshot.sequence > shown_sequence + 1)
            skipped += snapshot.sequence - shown_sequence - 1;
        shown_sequence = snapshot.sequence;
        const auto started = Clock::now();
        const bool rendered = show_overlay(snapshot);
        const auto finished = Clock::now();
        if (rendered)
            ++displayed;
        else
            ++skipped;
        if (profile) {
            if (rendered) {
                render_timing.add(finished - started);
                if (finished >= snapshot.image_timestamp)
                    age_timing.add(finished - snapshot.image_timestamp);
            }
            if (finished - report_started >= 2s) {
                const double seconds =
                    std::chrono::duration<double>(finished - report_started).count();
                LOG_INFO(MODULE,
                         "Display profile displayed={} fps={:.2f} latest_sequence={} "
                         "skipped_display_frames={} render_mean_ms={:.3f} "
                         "render_max_ms={:.3f} image_age_mean_ms={:.3f} image_age_max_ms={:.3f}",
                         displayed, static_cast<double>(displayed) / seconds, shown_sequence,
                         skipped, render_timing.mean_ms(), render_timing.max_ms,
                         age_timing.mean_ms(), age_timing.max_ms);
                report_started = finished;
                displayed = skipped = 0;
                render_timing = {};
                age_timing = {};
            }
        }
    }
    if (display_ready_) {
        try {
            cv::destroyWindow(DISPLAY_WINDOW);
        } catch (const cv::Exception& error) {
            LOG_WARN(MODULE, "Display cleanup failed: {}", error.what());
        }
    }
}

bool AutoAimRuntime::show_overlay(const DisplayUpdate& snapshot) {
    const auto& image = snapshot.image;
    const auto& armors = snapshot.armors;
    const auto& target = snapshot.target;
    if (!display_ready_) {
        try {
            cv::namedWindow(DISPLAY_WINDOW, cv::WINDOW_NORMAL);
            cv::setWindowProperty(DISPLAY_WINDOW, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
            display_ready_ = true;
            LOG_INFO(MODULE, "Display overlay enabled on fullscreen AX650 screen");
        } catch (const cv::Exception& error) {
            LOG_WARN(MODULE, "Display overlay unavailable: {}", error.what());
            return false;
        }
    }
    if (display_rate_start_ == Clock::time_point{})
        display_rate_start_ = snapshot.inference_started;
    const auto display_elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - display_rate_start_).count();
    const double infer_fps = display_elapsed > 0.2
                                  ? static_cast<double>(snapshot.sequence) / display_elapsed
                                  : 0.0;

    // Center the camera image on the AX650's 16:9 screen without stretching it.
    const int display_width = std::max(image.cols, (image.rows * 16 + 8) / 9);
    const int display_height = std::max(image.rows, (image.cols * 9 + 15) / 16);
    cv::Mat display_canvas(display_height, display_width, image.type(), cv::Scalar::all(0));
    cv::Mat canvas = display_canvas(cv::Rect((display_width - image.cols) / 2,
                                           (display_height - image.rows) / 2,
                                           image.cols, image.rows));
    // 仅对显示副本提亮暗部，原始图像继续用于检测和几何解算。
    static const cv::Mat display_gamma_lut = [] {
        cv::Mat lut(1, 256, CV_8UC1);
        for (int value = 0; value < 256; ++value)
            lut.at<unsigned char>(0, value) = cv::saturate_cast<unsigned char>(
                255.0 * std::pow(static_cast<double>(value) / 255.0, 0.65));
        return lut;
    }();
    {
        tools::OpenCVWorkerGuard cv_workers(tools::OpenCVWorkerGuard::Policy::Try);
        if (cv_workers) {
            cv::LUT(image, display_gamma_lut, canvas);
        } else {
            // 视觉线程持续占用工作池时，在显示线程内完成同样的亮度映射。
            const auto* lut = display_gamma_lut.ptr<unsigned char>(0);
            const auto row_bytes = static_cast<std::size_t>(image.cols) * image.elemSize();
            for (int row = 0; row < image.rows; ++row) {
                const auto* input = image.ptr<unsigned char>(row);
                auto* output = canvas.ptr<unsigned char>(row);
                std::transform(input, input + row_bytes, output,
                               [lut](unsigned char value) { return lut[value]; });
            }
        }
    }
    int index = 0;
    for (const auto& armor : armors) {
        const cv::Scalar color = armor.pose_valid ? cv::Scalar(0, 255, 0)
                                                   : cv::Scalar(0, 200, 255);
        for (int corner = 0; corner < 4; ++corner) {
            cv::line(canvas, armor.points[corner], armor.points[(corner + 1) % 4],
                     color, 3, cv::LINE_AA);
            cv::circle(canvas, armor.points[corner], 8, cv::Scalar(0, 80, 255), -1,
                       cv::LINE_AA);
            cv::putText(canvas, std::format("{}", corner + 1),
                        armor.points[corner] + cv::Point2f(10, -10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2,
                        cv::LINE_AA);
        }
        const auto name = app::auto_aim::ARMOR_NAMES.at(
            static_cast<std::size_t>(armor.name));
        cv::putText(canvas, std::format("#{} {} {:.2f} {}", ++index, name,
                                        armor.confidence,
                                        armor.pose_valid ? "POSE_OK" : "POSE_WAIT"),
                    armor.box.tl() + cv::Point(0, -12), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    color, 2, cv::LINE_AA);
    }
    const auto& state = snapshot.tracker_state;
    const auto target_name = target ? app::auto_aim::ARMOR_NAMES.at(
        static_cast<std::size_t>(target->name)) : "none";
    const auto header = std::format("{}infer_fps={:.1f} detected={} tracker={} target={} {}",
                                    gimbal_ ? "" : "FIXED_CAMERA/NO_UART ",
                                    infer_fps, armors.size(), state,
                                    target_name, target && target->valid() ? "CONVERGED" : "WAITING");
    cv::rectangle(canvas, cv::Rect(0, 0, canvas.cols, 58), cv::Scalar(0, 0, 0), -1);
    cv::putText(canvas, header, cv::Point(18, 38), cv::FONT_HERSHEY_SIMPLEX, 1.0,
                cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
    cv::imshow(DISPLAY_WINDOW, display_canvas);
    cv::waitKey(1);
    return true;
}

void AutoAimRuntime::planning_loop() {
    const auto token = stopping_.get_token();
    const bool profile = profiling_enabled();
    planner_.set_profiling_enabled(profile);
    FILE* aim_trace = nullptr;
    Clock::time_point aim_trace_start{};
    std::uint64_t aim_trace_rows = 0;
    if (const char* trace_path = std::getenv("AX650_AIM_TRACE");
        trace_path && *trace_path) {
        aim_trace = std::fopen(trace_path, "w");
        if (aim_trace) {
            aim_trace_start = Clock::now();
            std::fprintf(aim_trace,
                         "time_ms,control,reason,target_yaw_deg,target_pitch_deg,"
                         "cmd_yaw_deg,cmd_pitch_deg,fb_yaw_deg,fb_pitch_deg,"
                         "dev_yaw_deg,dev_pitch_deg,cmd_dev_yaw_deg,cmd_dev_pitch_deg\n");
            std::fflush(aim_trace);
        }
    }
    auto profile_start = Clock::now();
    std::uint64_t sequence = 0;
    std::uint64_t cycles = 0, calls = 0, active_plans = 0, publications = 0;
    std::uint64_t discarded = 0, expired_completions = 0, new_observations = 0;
    std::uint64_t suppressed_inactive = 0;
    using InactiveKey = std::tuple<app::auto_aim::StopReason, std::uint64_t, std::uint64_t>;
    std::optional<InactiveKey> last_inactive;
    std::uint64_t yaw_iterations = 0, pitch_iterations = 0;
    std::uint64_t aim_calls = 0, trajectory_evaluations = 0, root_iterations = 0;
    StageTiming compute_timing, active_timing;
    double reference_ms = 0, yaw_mpc_ms = 0, pitch_mpc_ms = 0, rollout_ms = 0;
    double profiled_total_ms = 0;
    std::optional<Clock::time_point> last_observation;
    auto last_reason = app::auto_aim::StopReason::no_target;
    while (!token.stop_requested()) {
        const auto started = Clock::now();
        const auto update = latest_.read();
        const auto feedback = runtime_snapshot();
        const auto planning_now = Clock::now();
        app::auto_aim::Plan plan;
        if (feedback.mode == io::GimbalMode::AUTO_AIM && update.session == feedback.session) {
            const auto begin = Clock::now();
            plan = planner_.plan(update.target, feedback.state.bullet_speed, planning_now,
                                 gimbal_ ? std::optional<io::GimbalState>(feedback.state)
                                         : std::nullopt);
            const auto elapsed = Clock::now() - begin;
            ++calls;
            if (plan.control) {
                ++active_plans;
                active_timing.add(elapsed);
            }
            if (profile) {
                const auto& stages = planner_.profile();
                reference_ms += stages.reference_ms;
                yaw_mpc_ms += stages.yaw_mpc_ms;
                pitch_mpc_ms += stages.pitch_mpc_ms;
                rollout_ms += stages.rollout_ms;
                profiled_total_ms += stages.total_ms;
                yaw_iterations += stages.yaw_iterations;
                pitch_iterations += stages.pitch_iterations;
                aim_calls += stages.aim_calls;
                trajectory_evaluations += stages.trajectory_evaluations;
                root_iterations += stages.root_iterations;
            }
        }
        if (aim_trace) {
            constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
            constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
            const double time_ms =
                std::chrono::duration<double, std::milli>(planning_now - aim_trace_start).count();
            const double fb_yaw = feedback.state.yaw;
            const double fb_pitch = feedback.state.pitch;
            const double dev_yaw = std::remainder(plan.target_yaw - fb_yaw, kTwoPi);
            const double dev_pitch = plan.target_pitch - fb_pitch;
            const double cmd_dev_yaw = std::remainder(plan.yaw - fb_yaw, kTwoPi);
            const double cmd_dev_pitch = plan.pitch - fb_pitch;
            std::fprintf(aim_trace,
                         "%.3f,%d,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,"
                         "%.5f,%.5f,%.5f,%.5f\n",
                         time_ms, plan.control ? 1 : 0,
                         app::auto_aim::stop_reason_name(plan.reason),
                         plan.target_yaw * kRadToDeg, plan.target_pitch * kRadToDeg,
                         plan.yaw * kRadToDeg, plan.pitch * kRadToDeg,
                         fb_yaw * kRadToDeg, fb_pitch * kRadToDeg,
                         dev_yaw * kRadToDeg, dev_pitch * kRadToDeg,
                         cmd_dev_yaw * kRadToDeg, cmd_dev_pitch * kRadToDeg);
            if ((++aim_trace_rows % 64) == 0)
                std::fflush(aim_trace);
        }

        PlanningUpdate result;
        result.reason = plan.reason;
        auto& command = result.planned.command;
        command.control = plan.control;
        command.shoot = gimbal_ && config_.planner.auto_fire && plan.fire;
        command.yaw = plan.yaw;
        command.yaw_vel = plan.yaw_vel;
        command.yaw_acc = plan.yaw_acc;
        command.pitch = plan.pitch;
        command.pitch_vel = plan.pitch_vel;
        command.pitch_acc = plan.pitch_acc;
        result.planned.session = update.session;
        result.planned.tracking_generation = update.generation;
        if (update.target) {
            result.planned.observation_time = update.target->observation_time;
            if (!last_observation || *last_observation != update.target->observation_time) {
                ++new_observations;
                last_observation = update.target->observation_time;
            }
            try {
                // 截止时刻绑定原始量测；求解完成或100Hz重发都不能延长它。
                command.valid_until = app::auto_aim::target_time::add_seconds(
                    update.target->observation_time, config_.planner.max_target_age);
            } catch (const std::invalid_argument&) {
                command = {};
                result.reason = app::auto_aim::StopReason::invalid_target;
            }
        }
        const auto computed = Clock::now();
        result.planned.computed_at = computed;
        const auto current = latest_.read();
        const auto current_feedback = runtime_snapshot();
        if (command.control &&
            (current_feedback.mode != io::GimbalMode::AUTO_AIM ||
             current_feedback.session != update.session || !current.target ||
             current.session != update.session || current.generation != update.generation)) {
            command = {};
            result.reason = app::auto_aim::StopReason::invalid_target;
            ++discarded;
        } else if (command.control &&
                   (!command.valid_until || computed >= *command.valid_until)) {
            command = {};
            result.reason = app::auto_aim::StopReason::expired_observation;
            ++expired_completions;
        }
        if (token.stop_requested() || interrupted_->load(std::memory_order_relaxed))
            break;
        const auto published_reason = result.reason;
        const InactiveKey inactive_key{result.reason, result.planned.session,
                                       result.planned.tracking_generation};
        // 空目标/相同失败状态没有新角度：只通知状态变化，由发送线程维持心跳，
        // 避免每帧空结果制造无意义发送；有效规划从不合并或限速。
        if (command.control || !last_inactive || *last_inactive != inactive_key) {
            if (command.control)
                last_inactive.reset();
            else
                last_inactive = inactive_key;
            result.planned.sequence = ++sequence;
            latest_plan_.publish(std::move(result));
            plan_ready_.notify(sequence);
            ++publications;
        } else {
            ++suppressed_inactive;
        }
        ++cycles;
        compute_timing.add(Clock::now() - started);
        const auto now = Clock::now();
        if (profile && now - profile_start >= 2s) {
            const double seconds = std::chrono::duration<double>(now - profile_start).count();
            const double count = static_cast<double>(std::max<std::uint64_t>(calls, 1));
            LOG_INFO(MODULE,
                     "Planning profile cycles={} fps={:.2f} planner_calls={} active_plans={} "
                     "published={} update_fps={:.2f} suppressed_inactive={} discarded={} "
                     "expired_completions={} "
                     "new_observations={} compute_mean_ms={:.3f} compute_max_ms={:.3f} "
                     "active_planner_mean_ms={:.3f} active_planner_max_ms={:.3f}",
                     cycles, static_cast<double>(cycles) / seconds, calls, active_plans,
                     publications, static_cast<double>(publications) / seconds,
                     suppressed_inactive, discarded, expired_completions, new_observations, compute_timing.mean_ms(),
                     compute_timing.max_ms, active_timing.mean_ms(), active_timing.max_ms);
            LOG_INFO(MODULE,
                     "Planning stages calls={} reference_mean_ms={:.3f} yaw_mpc_mean_ms={:.3f} "
                     "pitch_mpc_mean_ms={:.3f} rollout_mean_ms={:.3f} total_mean_ms={:.3f} "
                     "yaw_iterations={} pitch_iterations={} aim_calls={} "
                     "trajectory_evaluations={} root_iterations={}",
                     calls, reference_ms / count, yaw_mpc_ms / count, pitch_mpc_ms / count,
                     rollout_ms / count, profiled_total_ms / count, yaw_iterations,
                     pitch_iterations, aim_calls, trajectory_evaluations, root_iterations);
            profile_start = now;
            cycles = calls = active_plans = publications = discarded = expired_completions = 0;
            suppressed_inactive = 0;
            new_observations = yaw_iterations = pitch_iterations = aim_calls = 0;
            trajectory_evaluations = root_iterations = 0;
            compute_timing = {};
            active_timing = {};
            reference_ms = yaw_mpc_ms = pitch_mpc_ms = rollout_ms = profiled_total_ms = 0;
        }
        if (published_reason != last_reason) {
            LOG_DEBUG(MODULE, "Planning status: {}",
                      app::auto_aim::stop_reason_name(published_reason));
            last_reason = published_reason;
        }
        // 有可用目标时不限速，完成一次就继续下一次；无输入/过期输入等待新快照，
        // 使用已消费的发布序号作谓词，防止 publish 与 wait 之间丢失唤醒。
        const bool wait_for_input =
            published_reason != app::auto_aim::StopReason::none &&
            published_reason != app::auto_aim::StopReason::solver_not_converged;
        if (wait_for_input)
            tracking_ready_.wait_until(token, update.sequence,
                                       Clock::now() + config_.gimbal.feedback_timeout);
    }
    if (aim_trace) {
        std::fflush(aim_trace);
        std::fclose(aim_trace);
    }
}

void AutoAimRuntime::control_loop() {
    const auto token = stopping_.get_token();
    const auto heartbeat = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(app::auto_aim::DT));
    const bool profile = profiling_enabled();
    auto profile_start = Clock::now();
    std::uint64_t cycles = 0, new_commands = 0, repeated_commands = 0;
    std::uint64_t expired = 0, invalidated = 0;
    std::uint64_t event_sends = 0, heartbeat_sends = 0;
    bool woke_for_plan = false;
    bool first_send = true;
    auto heartbeat_deadline = Clock::now() + heartbeat;
    std::uint64_t last_active_sequence = 0;
    StageTiming send_timing, interval_timing, plan_age_timing, observation_age_timing;
    StageTiming first_observation_timing;
    std::optional<Clock::time_point> previous_send;
    std::optional<Clock::time_point> newest_sent_observation;
    while (!token.stop_requested()) {
        const auto output = latest_plan_.read();
        const auto update = latest_.read();
        const auto feedback = runtime_snapshot();
        runtime::CurrentTarget target;
        target.present = update.target && update.target->valid();
        target.observed = target.present && update.target->observed;
        target.session = update.session;
        target.tracking_generation = update.generation;
        if (target.present)
            target.observation_time = update.target->observation_time;
        // 时间在读取快照后获取，发送线程只选用已完成的值，不外推、不补造新角度。
        const auto selected_at = Clock::now();
        const auto selected = runtime::select_command(output.planned, target, feedback, selected_at);
        if (selected.status == runtime::CommandStatus::active) {
            if (output.planned.sequence == last_active_sequence)
                ++repeated_commands;
            else {
                ++new_commands;
                last_active_sequence = output.planned.sequence;
            }
            if (profile) {
                plan_age_timing.add(selected_at - output.planned.computed_at);
                observation_age_timing.add(selected_at - *output.planned.observation_time);
                if (!newest_sent_observation ||
                    *output.planned.observation_time > *newest_sent_observation) {
                    first_observation_timing.add(selected_at - *output.planned.observation_time);
                    newest_sent_observation = output.planned.observation_time;
                }
            }
        } else if (selected.status == runtime::CommandStatus::expired_plan) {
            ++expired;
        } else {
            ++invalidated;
        }
        if (token.stop_requested() || interrupted_->load(std::memory_order_relaxed))
            break;
        const auto send_started = Clock::now();
        if (gimbal_)
            gimbal_->send(selected.command, selected.expected_session);
        const auto sent = Clock::now();
        if (profile && gimbal_)
            send_timing.add(sent - send_started);
        if (previous_send && profile)
            interval_timing.add(sent - *previous_send);
        previous_send = sent;
        ++cycles;
        if (first_send)
            first_send = false;
        else if (woke_for_plan)
            ++event_sends;
        else
            ++heartbeat_sends;
        static std::uint64_t all_cycles = 0;
        if ((++all_cycles % 150) == 0) {
            LOG_INFO(MODULE,
                     "Control stats cycles={} plan_sequence={} command_control={} "
                     "sender_status={} reason={} mode={} uart_enabled={} yaw={} pitch={}",
                     all_cycles, output.planned.sequence, selected.command.control,
                     runtime::command_status_name(selected.status),
                     app::auto_aim::stop_reason_name(output.reason),
                     (gimbal_ ? gimbal_->str(feedback.mode) : "FIXED_CAMERA"),
                     static_cast<bool>(gimbal_), selected.command.yaw, selected.command.pitch);
        }
        if (profile && sent - profile_start >= 2s) {
            const double seconds = std::chrono::duration<double>(sent - profile_start).count();
            LOG_INFO(MODULE,
                     "Control profile cycles={} fps={:.2f} interval_mean_ms={:.3f} "
                     "interval_max_ms={:.3f} send_mean_ms={:.3f} send_max_ms={:.3f} "
                     "send_calls={} new_commands={} new_command_fps={:.2f} "
                     "repeated_commands={} event_sends={} heartbeat_sends={} expired={} "
                     "invalidated={} plan_age_mean_ms={:.3f} "
                     "plan_age_max_ms={:.3f} observation_age_mean_ms={:.3f} "
                     "observation_age_max_ms={:.3f} first_observation_mean_ms={:.3f} "
                     "first_observation_max_ms={:.3f}",
                     cycles, static_cast<double>(cycles) / seconds, interval_timing.mean_ms(),
                     interval_timing.max_ms, send_timing.mean_ms(), send_timing.max_ms,
                     send_timing.calls, new_commands, static_cast<double>(new_commands) / seconds,
                     repeated_commands, event_sends, heartbeat_sends, expired, invalidated,
                     plan_age_timing.mean_ms(),
                     plan_age_timing.max_ms, observation_age_timing.mean_ms(),
                     observation_age_timing.max_ms, first_observation_timing.mean_ms(),
                     first_observation_timing.max_ms);
            profile_start = sent;
            cycles = new_commands = repeated_commands = expired = invalidated = 0;
            event_sends = heartbeat_sends = 0;
            send_timing = {};
            interval_timing = {};
            plan_age_timing = {};
            observation_age_timing = {};
            first_observation_timing = {};
        }
        // 新规划完成立即唤醒发送，可超过100Hz；没有新值时仅保留10ms心跳。
        // 这里的deadline是软件请求，实际超时仍受内核定时器与串口写入延迟影响。
        woke_for_plan = plan_ready_.wait_until(token, output.planned.sequence,
                                                heartbeat_deadline);
        if (!woke_for_plan && !token.stop_requested()) {
            // 心跳使用绝对10ms栅格，只在超时后推进，避免 sent+10ms 在粗粒度
            // 内核上因每轮处理开销持续向上取整为20ms。新规划事件不推进心跳。
            const auto now = Clock::now();
            if (now >= heartbeat_deadline) {
                const auto intervals = (now - heartbeat_deadline) / heartbeat + 1;
                heartbeat_deadline += heartbeat * intervals;
            }
        }
    }
    LOG_INFO(MODULE, "Sender stopped (event-driven planning updates, 10ms idle heartbeat)");
}

} // namespace task
