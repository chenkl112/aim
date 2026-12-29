#pragma once

#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stop_token>
#include <thread>
#include <string>
#include <list>
#include <opencv2/core.hpp>

#include "app/auto_aim/config.hpp"
#include "app/auto_aim/multithread/mt_yolo.hpp"
#include "app/auto_aim/pipeline.hpp"
#include "io/gimbal/gimbal.hpp"
#include "io/usbcamera/usbcamera.hpp"
#include "tools/latest_value.hpp"
#include "task/planned_command.hpp"
#include "task/sequence_event.hpp"

namespace task {

// 运行时拥有设备和工作线程；跟踪器只由跟踪线程访问，规划器只由规划线程访问。
// 所有工作线程共用一个停止源，异常和进程信号都进入同一条退出路径。
class AutoAimRuntime {
  public:
    // fixed_orientation 为显式固定相机 IMU 姿态（wxyz）；设置后不构造串口设备。
    explicit AutoAimRuntime(const app::auto_aim::AutoAimConfig& config,
                            std::optional<Eigen::Quaterniond> fixed_orientation = std::nullopt);
    ~AutoAimRuntime();
    int run(const std::atomic<bool>& interrupted);

  private:
    struct TrackingUpdate {
        std::optional<app::auto_aim::TargetSnapshot> target;
        std::uint64_t session = 0;
        std::uint64_t generation = 0;
        std::uint64_t sequence = 0;
    };
    struct PlanningUpdate {
        runtime::PlannedCommand planned;
        app::auto_aim::StopReason reason = app::auto_aim::StopReason::no_target;
    };

    struct DisplayUpdate {
        // Mat 持有共享像素的引用；生产后不修改原图，标注只写显示线程自己的画布。
        cv::Mat image;
        std::list<app::auto_aim::Armor> armors;
        std::optional<app::auto_aim::TargetSnapshot> target;
        std::string tracker_state;
        std::uint64_t sequence = 0;
        app::auto_aim::TargetClock::time_point inference_started{};
        app::auto_aim::TargetClock::time_point image_timestamp{};
    };

    io::GimbalSnapshot runtime_snapshot() const;
    void capture_loop();
    void tracking_loop();
    void planning_loop();
    void control_loop();
    void display_loop();
    bool show_overlay(const DisplayUpdate& snapshot);
    void stop();
    void join();
    void record_failure(const char* worker, std::exception_ptr error);

    const app::auto_aim::AutoAimConfig config_;
    const bool display_enabled_;
    const std::optional<Eigen::Quaterniond> fixed_orientation_;
    std::unique_ptr<io::Gimbal> gimbal_;
    io::USBCamera camera_;
    app::auto_aim::MultiThreadYOLO detector_;
    app::auto_aim::TrackingPipeline tracking_;
    app::auto_aim::Planner planner_;
    tools::LatestValue<TrackingUpdate> latest_;
    tools::LatestValue<PlanningUpdate> latest_plan_;
    tools::LatestValue<DisplayUpdate> latest_display_;
    runtime::SequenceEvent tracking_ready_;
    runtime::SequenceEvent plan_ready_;
    runtime::SequenceEvent display_ready_event_;
    std::stop_source stopping_;
    std::atomic<bool> failed_{false};
    const std::atomic<bool>* interrupted_ = nullptr;
    std::jthread capture_thread_;
    std::jthread tracking_thread_;
    std::jthread planning_thread_;
    std::jthread control_thread_;
    std::jthread display_thread_;
    bool display_ready_ = false;

    std::chrono::steady_clock::time_point display_rate_start_{};
};

} // namespace task
