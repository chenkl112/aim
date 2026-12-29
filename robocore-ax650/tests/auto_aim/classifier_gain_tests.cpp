#include "app/auto_aim/armor.hpp"
#include "app/auto_aim/armor_image.hpp"
#include "app/auto_aim/classifier.hpp"
#include "app/auto_aim/config.hpp"
#include "vision_fixture.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace app::auto_aim;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

Armor digit_armor(const cv::Mat& pattern, const std::vector<cv::Point2f>& corners) {
    Armor armor(1, 1.0f, cv::Rect(0, 0, pattern.cols, pattern.rows), corners);
    armor.pattern = pattern;
    return armor;
}

void gain_guard() {
    // 正常亮度：hi * gain 已远超 140，不能叠加额外增益。
    cv::Mat bright(32, 32, CV_8UC1, cv::Scalar(20));
    cv::rectangle(bright, {10, 8}, {21, 23}, cv::Scalar(200), cv::FILLED);
    require(classifier_input_gain(bright, 4.0) == 4.0,
            "High-brightness pattern was amplified on top of configure input_gain");

    // 短曝光低亮度：中心对比度明显，应补亮到约 210 灰阶。
    cv::Mat dim(32, 32, CV_8UC1, cv::Scalar(2));
    cv::rectangle(dim, {10, 8}, {21, 23}, cv::Scalar(15), cv::FILLED);
    const double dim_gain = classifier_input_gain(dim, 4.0);
    require(dim_gain > 4.0 && std::abs(dim_gain - 14.0) < 1e-6,
            "Low-brightness armor pattern did not receive adaptive gain");

    // 纯暗噪点没有有效前景对比度，不触发任何额外放大。
    cv::Mat noise(32, 32, CV_8UC1);
    for (int y = 0; y < noise.rows; ++y)
        for (int x = 0; x < noise.cols; ++x)
            noise.at<uchar>(y, x) = ((x + y) % 2 == 0) ? 2 : 3;
    require(classifier_input_gain(noise, 4.0) == 4.0,
            "Pure dark noise was amplified by adaptive gain");
    require(classifier_input_gain(noise, 1.0) == 1.0,
            "Pure dark noise changed the base classifier gain");
}

void dim_positive_detection(const ClassifierConfig& config) {
    Classifier classifier(config);
    const auto image = vision_fixture::hero_image();
    const std::array<cv::Point2f, 4> points = {
        cv::Point2f(280, 223), cv::Point2f(360, 223),
        cv::Point2f(360, 257), cv::Point2f(280, 257)};
    const cv::Mat pattern = extract_armor_pattern(image, points);
    require(!pattern.empty(), "Synthetic armor pattern crop is empty");
    const std::vector<cv::Point2f> corners(points.begin(), points.end());

    auto bright_armor = digit_armor(pattern, corners);
    classifier.classify(bright_armor);
    require(bright_armor.name == ArmorName::one && bright_armor.confidence > 0.8,
            "Bright synthetic red hero fixture failed digit classification");

    cv::Mat dim;
    pattern.convertTo(dim, -1, 0.06);
    auto dim_armor = digit_armor(dim, corners);
    classifier.classify(dim_armor);
    require(dim_armor.name == ArmorName::one && dim_armor.confidence > 0.8,
            "Low-brightness red hero pattern was not recovered by adaptive gain");
}

void dark_noise_negative_detection(const ClassifierConfig& config) {
    Classifier classifier(config);
    cv::Mat noise(32, 32, CV_8UC3);
    for (int y = 0; y < noise.rows; ++y)
        for (int x = 0; x < noise.cols; ++x) {
            const uchar value = ((x + y) % 2 == 0) ? 2 : 3;
            noise.at<cv::Vec3b>(y, x) = {value, value, value};
        }
    std::vector<cv::Point2f> corners = {
        {0, 0}, {31, 0}, {31, 31}, {0, 31}};
    auto armor = digit_armor(noise, corners);
    classifier.classify(armor);
    require(!is_robot_target(armor.name), "Pure dark noise was classified as a robot target");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected configuration path");
        const auto settings = load_auto_aim_config(argv[1]);
        gain_guard();
        // 分类器测试固定使用 OpenCV DNN 可加载的 ONNX 模型，与推理后端无关。
        auto classifier_config = settings.classifier;
        classifier_config.input_gain = 1.0;
        dim_positive_detection(classifier_config);
        dark_noise_negative_detection(classifier_config);
        std::cout << "PASS classifier adaptive gain guard, dim positive and dark noise negative\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
