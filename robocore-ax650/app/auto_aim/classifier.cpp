#include "classifier.hpp"

#include "tools/opencv_worker_guard.hpp"

#include <algorithm>
#include <array>
#if defined(ROBOCORE_AX650)
#include "ax650/profile.hpp"
#include <chrono>
#endif

#include <stdexcept>

namespace app::auto_aim {

double classifier_input_gain(const cv::Mat& small_gray, double base_gain) {
    if (small_gray.empty() || small_gray.type() != CV_8UC1)
        return base_gain;
    const int w = small_gray.cols;
    const int h = small_gray.rows;
    const int x0 = w * 24 / 100;
    const int x1 = std::max(x0 + 1, w - x0);
    const int y0 = h * 12 / 100;
    const int y1 = std::max(y0 + 1, h - y0);
    if (x1 <= x0 || y1 <= y0)
        return base_gain;
    const cv::Mat center = small_gray(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    const auto total = center.total();
    if (total < 4)
        return base_gain;
    std::array<std::size_t, 256> histogram{};
    for (int r = 0; r < center.rows; ++r) {
        const auto* row = center.ptr<uchar>(r);
        for (int c = 0; c < center.cols; ++c)
            ++histogram[row[c]];
    }
    const auto value_at = [&](std::size_t index) {
        std::size_t cumulative = 0;
        for (std::size_t value = 0; value < histogram.size(); ++value) {
            cumulative += histogram[value];
            if (cumulative > index)
                return static_cast<double>(value);
        }
        return 255.0;
    };
    const double bg = value_at(total * 20 / 100);
    const double p95 = value_at(total * 95 / 100);
    double max_val = 0.0;
    for (std::size_t value = histogram.size(); value > 0; --value) {
        if (histogram[value - 1] != 0) {
            max_val = static_cast<double>(value - 1);
            break;
        }
    }
    const double hi = std::max(p95, max_val * 0.85);
    double gain = base_gain;
    if (hi * gain < 140.0 && (hi - bg) >= 1.5) {
        gain = std::clamp(210.0 / std::max(1.0, hi), gain, 64.0);
    }
    return gain;
}

Classifier::Classifier(const std::string& config_path)
    : Classifier(load_classifier_config(config_path)) {}

Classifier::Classifier(const ClassifierConfig& config) : input_gain_(config.input_gain) {
    validate(config);
#if defined(ROBOCORE_AX650)
    if (config.model_path.ends_with(".axmodel")) {
        engine_ = std::make_unique<ax650::Engine>();
        engine_->load(config.model_path, 32, 32, 9, 1, {}, 1);
        return;
    }
#endif
    net_ = cv::dnn::readNetFromONNX(config.model_path);
}

void Classifier::classify(Armor& armor) {
    armor.name = ArmorName::not_armor;
    armor.confidence = 0;
    if (armor.pattern.empty())
        return;

    if (armor.pattern.type() != CV_8UC3) {
        throw std::invalid_argument("Classifier expects an 8-bit BGR pattern");
    }
    cv::Mat gray;
    {
        tools::OpenCVWorkerGuard cv_workers;
        cv::cvtColor(armor.pattern, gray, cv::COLOR_BGR2GRAY);
    }

    input_.setTo(0);
    const auto x_scale = 32.0 / gray.cols;
    const auto y_scale = 32.0 / gray.rows;
    const auto scale = std::min(x_scale, y_scale);
    const auto h = std::min(32, static_cast<int>(gray.rows * scale));
    const auto w = std::min(32, static_cast<int>(gray.cols * scale));

    if (h <= 0 || w <= 0)
        return;

    // 短曝光下装甲板中部图案灰度极低，先排除左右灯条区域估计中部前景对比度，
    // 在原分辨率按需补亮后再缩小，避免 INTER_AREA 平均先把细数字笔画压没。
    const double gain = classifier_input_gain(gray, input_gain_);
    if (gain != 1.0)
        gray.convertTo(gray, CV_8U, gain);

    cv::Mat small_gray;
    {
        tools::OpenCVWorkerGuard cv_workers;
        const int interpolation = scale < 0.8 ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(gray, small_gray, {w, h}, 0, 0, interpolation);
    }
    small_gray.copyTo(input_(cv::Rect(0, 0, w, h)));

    cv::Mat outputs;
#if defined(ROBOCORE_AX650)
    const auto infer_started = std::chrono::steady_clock::now();
    if (engine_) {
        const auto detection_sample = ax650::inference_sample;
        outputs = engine_->infer_gray(input_).reshape(1, 1).clone();
        ax650::classifier_npu_ms += ax650::inference_sample.engine_ms;
        ++ax650::classifier_npu_calls;
        ++ax650::classifier_npu_total;
        ax650::inference_sample = detection_sample;
    } else
#endif
    {
        cv::dnn::blobFromImage(input_, blob_, 1.0 / 255.0, cv::Size(), cv::Scalar());
        net_.setInput(blob_);
        outputs = net_.forward();
    }
#if defined(ROBOCORE_AX650)
    ax650::classifier_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - infer_started)
            .count();
    ++ax650::classifier_calls;
#endif
    // 类别索引与 ArmorName 固定对应；异常模型输出不能静默转换成非法枚举。
    if (outputs.type() != CV_32F || outputs.total() != ARMOR_NAMES.size() ||
        !cv::checkRange(outputs)) {
        throw std::runtime_error("Classifier output must contain nine finite float32 logits");
    }

    float max = *std::max_element(outputs.begin<float>(), outputs.end<float>());
    cv::exp(outputs - max, outputs);
    float sum = cv::sum(outputs)[0];
    outputs /= sum;

    double confidence;
    cv::Point label_point;
    cv::minMaxLoc(outputs.reshape(1, 1), nullptr, &confidence, nullptr, &label_point);
    int label_id = label_point.x;

    armor.confidence = confidence;
    armor.name = static_cast<ArmorName>(label_id);
}

} // namespace app::auto_aim
