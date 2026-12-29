#ifndef TGU_ROBOCORE_2027_USBCAMERA_HPP
#define TGU_ROBOCORE_2027_USBCAMERA_HPP
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <memory>
#include <optional>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "io/device_config.hpp"

namespace io {

class USBCamera {
  public:
    explicit USBCamera(const CameraConfig& config);
    explicit USBCamera(int device_index, int width = 0, int height = 0, double fps = 0.0);
    explicit USBCamera(const std::string& source, int width = 0, int height = 0, double fps = 0.0);
    explicit USBCamera(const std::variant<int, std::string>& source, int width = 0, int height = 0,
                       double fps = 0.0);
    ~USBCamera();

    void read(cv::Mat& img, std::chrono::steady_clock::time_point& timestamp);
    void stop();
    bool ok() const { return ok_; }

  private:
    void open(const std::variant<int, std::string>& src, int width, int height, double fps,
              double exposure_us);
    void capture_thread();

    // The Hikrobot MVS backend is selected with a source such as mvs://DA3694213.
    void open_mvs(const std::string& source, int width, int height, double fps,
                  double exposure_us);
    void close_mvs();
    bool read_mvs(cv::Mat& image);
    bool is_mvs_source() const;

    cv::VideoCapture cap_;
    std::variant<int, std::string> source_;
    int width_;
    int height_;
    double fps_;
    double exposure_us_;
    std::optional<double> gain_db_;
    // 非正配置仅在 MVS 后端表示关闭设备帧率上限；通用后端仍用原有 FPS 策略。
    bool mvs_unlimited_ = false;

    void* mvs_handle_ = nullptr;
    std::vector<unsigned char> mvs_buffer_;
    unsigned int mvs_payload_size_ = 0;
    int mvs_width_ = 0;
    int mvs_height_ = 0;
    std::chrono::steady_clock::time_point mvs_last_frame_{};
    // 成功重开设备后递增，使采集和交付统计不会跨串流会话混算。
    std::atomic<std::uint64_t> mvs_generation_{0};

    std::mutex mutex_;
    std::condition_variable frame_cv_;
    std::shared_ptr<cv::Mat> latest_frame_;
    std::chrono::steady_clock::time_point latest_timestamp_;
    std::uint64_t frame_sequence_ = 0;
    std::uint64_t consumed_sequence_ = 0;

    std::thread thread_;
    std::atomic<bool> quit_{false};
    std::atomic<bool> ok_{false};
};

} // namespace io

#endif // TGU_ROBOCORE_2027_USBCAMERA_HPP
