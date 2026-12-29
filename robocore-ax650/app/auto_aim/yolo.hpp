#ifndef TGU_ROBOCORE_2027_YOLO_HPP
#define TGU_ROBOCORE_2027_YOLO_HPP
#pragma once

#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>

#include "armor.hpp"
#include "config.hpp"

namespace app::auto_aim {

// 预处理后的单帧输入。AX650 后端把缩放放到独立线程，和上一帧的 NPU/后处理重叠。
struct PreparedYoloInput {
    cv::Mat image;
    cv::Mat input;
    double scale = 1.0;
    cv::Point2f offset{};
    int frame_count = -1;
    bool ready = false;
};

class YOLOBase {
  public:
    virtual ~YOLOBase() = default;
    virtual std::list<Armor> detect(const cv::Mat& img, int frame_count) = 0;
    virtual std::list<Armor> postprocess(double scale, const cv::Mat& output,
                                         const cv::Mat& bgr_img, int frame_count) = 0;
    virtual PreparedYoloInput prepare(const cv::Mat& img, int frame_count) {
        PreparedYoloInput prepared;
        prepared.image = img;
        prepared.frame_count = frame_count;
        return prepared;
    }
    virtual std::list<Armor> detect_prepared(PreparedYoloInput& prepared) {
        return detect(prepared.image, prepared.frame_count);
    }
};

class YOLO {
  public:
    YOLO(const std::string& config_path, bool debug = true);
    YOLO(const YoloConfig& config, const ClassifierConfig& classifier, bool debug = true);

    std::list<Armor> detect(const cv::Mat& img, int frame_count = -1);
    PreparedYoloInput prepare(const cv::Mat& img, int frame_count = -1);
    std::list<Armor> detect_prepared(PreparedYoloInput& prepared);

    std::list<Armor> postprocess(double scale, const cv::Mat& output, const cv::Mat& bgr_img,
                                 int frame_count);

  private:
    explicit YOLO(const VisionConfig& config, bool debug);
    std::unique_ptr<YOLOBase> yolo_;
};

} // namespace app::auto_aim

#endif // TGU_ROBOCORE_2027_YOLO_HPP
