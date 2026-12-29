#ifndef TGU_ROBOCORE_2027_CLASSIFIER_HPP
#define TGU_ROBOCORE_2027_CLASSIFIER_HPP
#pragma once

#include <opencv2/opencv.hpp>
#include <string>

#include "armor.hpp"
#include "config.hpp"
#if defined(ROBOCORE_AX650)
#include "ax650/engine.hpp"
#endif

namespace app::auto_aim {

// 返回灰度图案的实际输入增益；中部图案对比度不足时在 base_gain 之上按需补亮。
double classifier_input_gain(const cv::Mat& small_gray, double base_gain);

class Classifier {
  public:
    explicit Classifier(const std::string& config_path);
    explicit Classifier(const ClassifierConfig& config);
    Classifier(const Classifier&) = delete;
    Classifier& operator=(const Classifier&) = delete;

    void classify(Armor& armor);

  private:
    double input_gain_ = 1.0;
    cv::dnn::Net net_;
#if defined(ROBOCORE_AX650)
    std::unique_ptr<ax650::Engine> engine_;
#endif
    cv::Mat input_ = cv::Mat::zeros(32, 32, CV_8UC1);
    cv::Mat blob_;
};

} // namespace app::auto_aim

#endif // TGU_ROBOCORE_2027_CLASSIFIER_HPP
