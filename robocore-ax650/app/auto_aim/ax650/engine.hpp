#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace app::auto_aim::ax650 {

// 当前调用线程的真实 AX_ENGINE_RunSync 统计，不包括解码、预处理及后处理。
struct InferenceSample {
    double input_ms = 0;
    double engine_ms = 0;
    double output_ms = 0;
    std::uint64_t calls = 0;
    bool success = false;
};
inline thread_local InferenceSample inference_sample;

class Engine {
  public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // 输入为 NHWC RGB888，归一化由编译时的输入处理器完成；输出为 FP32 特征行。
    void load(const std::string& path, std::size_t width, std::size_t height, std::size_t features,
              std::size_t candidates, std::vector<std::size_t> output_partitions = {},
              std::size_t input_channels = 3);
    cv::Mat infer_bgr(const cv::Mat& image);
    cv::Mat infer_gray(const cv::Mat& image);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    cv::Mat infer(const cv::Mat& image);
};

} // namespace app::auto_aim::ax650
