#include "yolov8.hpp"

#include "tools/opencv_worker_guard.hpp"
#include "keypoints.hpp"
#if !defined(ROBOCORE_AX650)
#include "model_runtime.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <stdexcept>

#include "armor_image.hpp"
#include "corner_refiner.hpp"
#include "roi.hpp"
#if defined(ROBOCORE_AX650)
#include "../ax650/profile.hpp"
#endif
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

static constexpr const char* MODULE = "AUTO_AIM";

namespace app::auto_aim {

YOLOV8::YOLOV8(const std::string& config_path, bool debug)
    : YOLOV8(load_vision_config(config_path), debug) {}

YOLOV8::YOLOV8(const VisionConfig& config, bool debug)
    : YOLOV8(config.yolo, config.classifier, debug) {}

YOLOV8::YOLOV8(const YoloConfig& config, const ClassifierConfig& classifier, bool debug)
    : classifier_(classifier), device_(config.device), model_path_(config.model_path),
      debug_(debug), use_roi_(config.use_roi), min_confidence_(config.min_confidence),
      configured_roi_(config.roi_x, config.roi_y, config.roi_width, config.roi_height) {
    validate(config);
#if defined(ROBOCORE_AX650)
    sp25_model_ = model_path_.find("SKD250526") != std::string::npos;
    input_height_ = sp25_model_ ? 512 : network_height_;
    if (sp25_model_)
        engine_.load(model_path_, network_width_, input_height_, 6720, 21, {6720});
    else
        engine_.load(model_path_, network_width_, input_height_, 14, 6300, {4, 2, 8});
    input_image_.create(static_cast<int>(input_height_), static_cast<int>(network_width_),
                        CV_8UC3);
    LOG_INFO(MODULE, "Loaded YOLO model {} on AX650 NPU", model_path_);
#else
    auto model = core_.read_model(model_path_);
    const auto model_shape = model->input().get_shape();
    const ov::Shape expected_shape = {1, 3, network_height_, network_width_};
    if (model_shape != expected_shape) {
        throw std::runtime_error(std::format("YOLO model input must be NCHW 1x3x{}x{}, got {}",
                                             network_height_, network_width_,
                                             model->input().get_partial_shape().to_string()));
    }
    const ov::Shape expected_output_shape = {1, 14, 6300};
    if (model->output().get_shape() != expected_output_shape) {
        throw std::runtime_error(std::format("YOLO model output must be 1x14x6300, got {}",
                                             model->output().get_partial_shape().to_string()));
    }

    ov::preprocess::PrePostProcessor ppp(model);
    auto& input = ppp.input();

    input.tensor()
        .set_element_type(ov::element::u8)
        .set_shape({1, network_height_, network_width_, 3})
        .set_layout("NHWC")
        .set_color_format(ov::preprocess::ColorFormat::BGR);

    input.model().set_layout("NCHW");

    input.preprocess()
        .convert_element_type(ov::element::f32)
        .convert_color(ov::preprocess::ColorFormat::RGB)
        .scale(255.0);

    model = ppp.build();
    compiled_model_ = detail::compile_yolov8(core_, model, device_);
    input_image_.create(static_cast<int>(network_height_), static_cast<int>(network_width_),
                        CV_8UC3);
    input_tensor_ =
        ov::Tensor(ov::element::u8, {1, network_height_, network_width_, 3}, input_image_.data);
    infer_request_ = compiled_model_.create_infer_request();
    infer_request_.set_input_tensor(input_tensor_);
    LOG_INFO(MODULE, "Loaded YOLO model {} with 640x480 network input and FP32 inference",
             model_path_);
#endif
}

std::list<Armor> YOLOV8::detect(const cv::Mat& raw_img, int frame_count) {
#if defined(ROBOCORE_AX650)
    if (!sp25_model_) {
        auto prepared = prepare(raw_img, frame_count);
        return detect_prepared(prepared);
    }
#endif
    if (raw_img.empty()) {
        LOG_WARN(MODULE, "Empty img, camera drop!");
        return std::list<Armor>();
    }

    if (raw_img.type() != CV_8UC3) {
        throw std::invalid_argument("YOLO expects an 8-bit BGR image");
    }
    const auto roi = effective_yolo_roi(configured_roi_, use_roi_, raw_img.size());
    if (roi.empty()) {
        LOG_ERROR(MODULE, "Configured YOLO ROI is outside the image");
        return {};
    }
    const cv::Mat bgr_img = raw_img(roi);
    const cv::Point2f offset(static_cast<float>(roi.x), static_cast<float>(roi.y));

    if (sp25_model_) {
        cv::Mat inference_input;
        if (bgr_img.cols == static_cast<int>(network_width_) &&
            bgr_img.rows == static_cast<int>(input_height_)) {
            inference_input = bgr_img;
        } else {
            {
                tools::OpenCVWorkerGuard cv_workers;
                cv::resize(bgr_img, input_image_,
                           {static_cast<int>(network_width_), static_cast<int>(input_height_)});
            }
            inference_input = input_image_;
        }
#if defined(ROBOCORE_AX650)
        cv::Mat output = engine_.infer_bgr(inference_input);
        return parse_sp25(output, raw_img, frame_count);
#else
        throw std::runtime_error("SP25 AX650 model requires the AX650 backend");
#endif
    }

    const double scale = detection_scale(bgr_img);
    if (!(scale > 0.0))
        return {};
    const int h = static_cast<int>(bgr_img.rows * scale);
    const int w = static_cast<int>(bgr_img.cols * scale);
    if (w <= 0 || h <= 0)
        return {};
#if defined(ROBOCORE_AX650)
    return {};
#else
    // 清空上一帧的补边，复用固定内存；宽高比或尺度变化时也不会遗留旧图像。
    {
        tools::OpenCVWorkerGuard cv_workers;
        input_image_.setTo(cv::Scalar::all(0));
        cv::resize(bgr_img, input_image_(cv::Rect(0, 0, w, h)), {w, h});
    }
    infer_request_.infer();

    auto output_tensor = infer_request_.get_output_tensor();
    const auto output_shape = output_tensor.get_shape();
    if (output_shape != ov::Shape({1, 14, 6300}) ||
        output_tensor.get_element_type() != ov::element::f32) {
        throw std::runtime_error("YOLO output must be float32 1x14x6300");
    }
    cv::Mat output(static_cast<int>(output_shape[1]), static_cast<int>(output_shape[2]), CV_32F,
                   output_tensor.data<float>());
    auto armors = parse(scale, output, raw_img, frame_count, offset);
    if (debug_)
        draw_detections(raw_img, armors, frame_count);
    return armors;
#endif
}

PreparedYoloInput YOLOV8::prepare(const cv::Mat& raw_img, int frame_count) {
    PreparedYoloInput prepared;
    prepared.image = raw_img;
    prepared.frame_count = frame_count;
#if defined(ROBOCORE_AX650)
    if (sp25_model_)
        return prepared;
    if (raw_img.empty()) {
        LOG_WARN(MODULE, "Empty img, camera drop!");
        return prepared;
    }
    if (raw_img.type() != CV_8UC3)
        throw std::invalid_argument("YOLO expects an 8-bit BGR image");
    const auto roi = effective_yolo_roi(configured_roi_, use_roi_, raw_img.size());
    if (roi.empty()) {
        LOG_ERROR(MODULE, "Configured YOLO ROI is outside the image");
        return prepared;
    }
    const cv::Mat bgr_img = raw_img(roi);
    const double scale = detection_scale(bgr_img);
    if (!(scale > 0.0))
        return prepared;
    const int h = static_cast<int>(bgr_img.rows * scale);
    const int w = static_cast<int>(bgr_img.cols * scale);
    if (w <= 0 || h <= 0)
        return prepared;
    prepared.input =
        cv::Mat(static_cast<int>(network_height_), static_cast<int>(network_width_), CV_8UC3,
                cv::Scalar::all(0));
    {
        tools::OpenCVWorkerGuard cv_workers;
        cv::resize(bgr_img, prepared.input(cv::Rect(0, 0, w, h)), {w, h});
    }
    prepared.scale = scale;
    prepared.offset = {static_cast<float>(roi.x), static_cast<float>(roi.y)};
    prepared.ready = true;
#else
    (void)raw_img;
    (void)frame_count;
#endif
    return prepared;
}

std::list<Armor> YOLOV8::detect_prepared(PreparedYoloInput& prepared) {
#if defined(ROBOCORE_AX650)
    if (!prepared.ready) {
        if (sp25_model_)
            return detect(prepared.image, prepared.frame_count);
        return {};
    }
    cv::Mat output = engine_.infer_bgr(prepared.input);
    auto armors =
        parse(prepared.scale, output, prepared.image, prepared.frame_count, prepared.offset);
    if (debug_)
        draw_detections(prepared.image, armors, prepared.frame_count);
    return armors;
#else
    return detect(prepared.image, prepared.frame_count);
#endif
}

double YOLOV8::detection_scale(const cv::Mat& bgr_img) const {
    if (bgr_img.empty())
        return 0.0;
    // sp25 的 YOLO 固定按 416 边长等比缩放；这里仍用 640x480 网络画布，
    // 把等比缩放后的图像放在画布左上角。小图保持原有整幅缩放行为。
    constexpr double sp25_input_size = 416.0;
    const bool fits_network = bgr_img.cols <= static_cast<int>(network_width_) &&
                              bgr_img.rows <= static_cast<int>(network_height_);
    if (fits_network)
        return std::min(static_cast<double>(network_height_) / bgr_img.rows,
                        static_cast<double>(network_width_) / bgr_img.cols);
    return std::min(sp25_input_size / bgr_img.rows, sp25_input_size / bgr_img.cols);
}

std::list<Armor> YOLOV8::parse_sp25(const cv::Mat& output,
                                         const cv::Mat& bgr_img, int frame_count) {
    (void)frame_count;
    if (output.rows != 6720 || output.cols != 21 || output.type() != CV_32F)
        throw std::invalid_argument("SP25 model output must be float32 21x6720");

    struct Candidate {
        std::vector<cv::Point2f> points;
        cv::Rect box;
        float confidence;
        int tag;
        int color;
    };
    std::vector<Candidate> candidates;
    constexpr float threshold = 0.7f;
    int stride = 8;
    int x_center = 0;
    int y_center = 0;
    const float scale_x = static_cast<float>(bgr_img.cols) / 640.0f;
    const float scale_y = static_cast<float>(bgr_img.rows) / 512.0f;

    auto argmax = [](const float* values, int count) {
        return static_cast<int>(std::max_element(values, values + count) - values);
    };

    for (int i = 0; i < 6720; ++i) {
        const float* row = output.ptr<float>(i);
        const float confidence = row[8];
        if (std::isfinite(confidence) && confidence >= threshold) {
            std::array<cv::Point2f, 4> raw_points;
            for (int p = 0; p < 4; ++p) {
                raw_points[p] =
                    {(row[p * 2] * 2.0f * stride + x_center) * scale_x,
                     (row[p * 2 + 1] * 2.0f * stride + y_center) * scale_y};
            }
            // SP25 model order is LT, LB, RT, RB. The PnP path expects
            // LT, RT, RB, LB.
            std::vector<cv::Point2f> points{
                raw_points[0], raw_points[2], raw_points[3], raw_points[1]};
            float min_x = points[0].x;
            float min_y = points[0].y;
            float max_x = points[0].x;
            float max_y = points[0].y;
            for (const auto& point : points) {
                min_x = std::min(min_x, point.x);
                min_y = std::min(min_y, point.y);
                max_x = std::max(max_x, point.x);
                max_y = std::max(max_y, point.y);
            }
            // SKD 的编号类别直接表示数字；额外加一会把实物 4 号误报为 5 号。
            candidates.push_back(
                {std::move(points),
                 cv::Rect(cvFloor(min_x), cvFloor(min_y), cvCeil(max_x - min_x),
                          cvCeil(max_y - min_y)),
                 confidence, argmax(row + 9, 8), argmax(row + 17, 2)});
        }

        x_center += stride;
        if (x_center == 640) {
            x_center = 0;
            y_center += stride;
        }
        if (y_center == 512) {
            y_center = 0;
            stride *= 2;
        }
    }

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    for (const auto& candidate : candidates) {
        boxes.push_back(candidate.box);
        scores.push_back(candidate.confidence);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, threshold, nms_threshold_, keep);

    std::list<Armor> armors;
    for (const int index : keep) {
        const auto& candidate = candidates[index];
        const int tag = candidate.tag;
        const auto name = tag >= 1 && tag <= 5
                              ? static_cast<ArmorName>(tag - 1)
                              : tag == 6 || tag == 7 ? ArmorName::sentry
                                                       : tag == 8 ? ArmorName::outpost
                                                                   : ArmorName::base;
        Armor armor(candidate.color == 0 ? 1 : 0, candidate.confidence,
                    candidate.box, candidate.points);
        armor.class_id = tag;
        armor.color = candidate.color == 0 ? Color::red : Color::blue;
        armor.name = name;
        // SP25 也必须调用独立数字分类器；保留 raw tag 用于诊断编号映射。
        armor.pattern = get_pattern(bgr_img, armor);
        classifier_.classify(armor);
        if (!check_name(armor))
            continue;
        armor.type = armor_type_from_name(armor.name);
        armor.center_norm = {armor.center.x / bgr_img.cols, armor.center.y / bgr_img.rows};
        armors.push_back(std::move(armor));
    }
    static std::uint64_t sp25_diag_frames = 0;
    if ((++sp25_diag_frames % 60) == 0) {
        LOG_INFO(MODULE, "SP25 armors={} keep={}", armors.size(), keep.size());
        for (const auto& armor : armors)
            LOG_INFO(MODULE, "SP25 armor tag={} color={} name={} conf={:.3f}",
                     armor.class_id, static_cast<int>(armor.color),
                     ARMOR_NAMES.at(static_cast<std::size_t>(armor.name)),
                     armor.confidence);
    }
    return armors;
}

std::list<Armor> YOLOV8::parse(double scale, const cv::Mat& output, const cv::Mat& bgr_img,
                               int frame_count, cv::Point2f offset) {
    if (!std::isfinite(scale) || scale <= 0 || output.dims != 2 || output.type() != CV_32F ||
        output.rows != 14 || output.cols != 6300 || bgr_img.empty() || bgr_img.type() != CV_8UC3) {
        throw std::invalid_argument(
            "YOLO postprocess expects positive scale, float32 14x6300 output and BGR image");
    }
    std::array<const float*, 14> channels;
    for (int c = 0; c < 14; ++c)
        channels[c] = output.ptr<float>(c);

    float max_score = 0.0f;
    int candidates = 0;
    for (int r = 0; r < output.cols; ++r) {
        const float score = std::max(channels[4][r], channels[5][r]);
        if (std::isfinite(score)) {
            max_score = std::max(max_score, score);
            if (score >= score_threshold_)
                ++candidates;
        }
    }
    static std::uint64_t parse_frames = 0;
    if ((++parse_frames % 60) == 0)
        LOG_INFO(MODULE, "YOLO output max_score={:.4f} candidates_ge_threshold={}",
                 max_score, candidates);

    std::vector<int> ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;
    std::vector<std::vector<cv::Point2f>> armors_key_points;

    for (int r = 0; r < output.cols; ++r) {
        const float first = channels[4][r], second = channels[5][r];
        if (!std::isfinite(first) || !std::isfinite(second))
            continue;
        const int class_id = second > first ? 1 : 0;
        const float score = class_id ? second : first;
        if (score < score_threshold_)
            continue;
        bool finite = true;
        for (int c = 0; c < 14; ++c)
            finite = finite && std::isfinite(channels[c][r]);
        if (!finite)
            continue;
        std::vector<cv::Point2f> armor_key_points;
        armor_key_points.reserve(4);
        const float x = channels[0][r], y = channels[1][r];
        const float w = channels[2][r], h = channels[3][r];
        // 网络异常输出不能进入浮点转整数和 NMS 的边界运算。
        constexpr double coordinate_limit = std::numeric_limits<int>::max() / 8.0;
        if (w <= 0 || h <= 0 || std::abs(x / scale) > coordinate_limit ||
            std::abs(y / scale) > coordinate_limit || w / scale > coordinate_limit ||
            h / scale > coordinate_limit)
            continue;
        auto left = static_cast<int>((x - 0.5 * w) / scale);
        auto top = static_cast<int>((y - 0.5 * h) / scale);
        auto width = static_cast<int>(w / scale);
        auto height = static_cast<int>(h / scale);
        if (width <= 0 || height <= 0)
            continue;

        for (int i = 0; i < 4; i++) {
            float x = channels[6 + i * 2][r] / scale;
            float y = channels[7 + i * 2][r] / scale;
            cv::Point2f kp = {x, y};
            armor_key_points.push_back(kp);
        }
        ids.emplace_back(class_id);
        confidences.emplace_back(score);
        boxes.emplace_back(left, top, width, height);
        armors_key_points.emplace_back(armor_key_points);
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

    int decode_rejected = 0;
    std::list<Armor> armors;
    for (const auto& i : indices) {
        if (!decode_yolov8_keypoints(armors_key_points[i])) {
            ++decode_rejected;
            continue;
        }
        armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i], offset);
    }

    static std::uint64_t diagnostics_frame = 0;
    if ((++diagnostics_frame % 60) == 0 && !indices.empty()) {
        const auto& points = armors_key_points[indices.front()];
        LOG_INFO(MODULE, "YOLO postprocess candidates={} nms={} decode_rejected={} first_points=({:.1f},{:.1f}) ({:.1f},{:.1f}) ({:.1f},{:.1f}) ({:.1f},{:.1f})",
                 candidates, indices.size(), decode_rejected,
                 points[0].x, points[0].y, points[1].x, points[1].y,
                 points[2].x, points[2].y, points[3].x, points[3].y);
    }

    const cv::Rect roi_bounds(
        std::clamp(cvRound(offset.x), 0, bgr_img.cols),
        std::clamp(cvRound(offset.y), 0, bgr_img.rows),
        std::max(0, bgr_img.cols - std::clamp(cvRound(offset.x), 0, bgr_img.cols)),
        std::max(0, bgr_img.rows - std::clamp(cvRound(offset.y), 0, bgr_img.rows)));
    const auto active_roi = use_roi_ ? effective_yolo_roi(configured_roi_, true, bgr_img.size())
                                     : roi_bounds;
    const cv::Mat roi_img = active_roi.empty() ? bgr_img : bgr_img(active_roi);
    const cv::Point2f roi_origin =
        active_roi.empty() ? cv::Point2f(0.f, 0.f)
                           : cv::Point2f(static_cast<float>(active_roi.x),
                                         static_cast<float>(active_roi.y));

    for (auto it = armors.begin(); it != armors.end();) {
        Armor local_armor = *it;
        for (auto& pt : local_armor.points)
            pt -= roi_origin;
        local_armor.center -= roi_origin;

        it->pattern = extract_armor_pattern(roi_img, local_armor.points);
        classifier_.classify(*it);

        if (!check_name(*it)) {
            it = armors.erase(it);
            continue;
        }

        // 分类确认后对两侧物理灯条做局部角点精修，抑制关键点抖动造成的 PnP 重投影波动。
        if (refine_armor_corners(local_armor, roi_img)) {
            for (std::size_t k = 0; k < it->points.size(); ++k)
                it->points[k] = local_armor.points[k] + roi_origin;
            it->center = local_armor.center + roi_origin;
        }

        it->type = armor_type_from_name(it->name);
        it->center_norm = get_center_norm(bgr_img, it->center);
        ++it;
    }

    return armors;
}

bool YOLOV8::check_name(const Armor& armor) const {
    const bool name_ok = is_robot_target(armor.name);
    auto confidence_ok = armor.confidence > min_confidence_;
    return name_ok && confidence_ok;
}

cv::Point2f YOLOV8::get_center_norm(const cv::Mat& bgr_img, const cv::Point2f& center) const {
    auto h = bgr_img.rows;
    auto w = bgr_img.cols;
    return {center.x / w, center.y / h};
}

cv::Mat YOLOV8::get_pattern(const cv::Mat& bgr_img, const Armor& armor) const {
    return extract_armor_pattern(bgr_img, armor.points);
}

void YOLOV8::draw_detections(const cv::Mat& img, const std::list<Armor>& armors,
                             int frame_count) const {
    auto detection = img.clone();
    tools::draw_text(detection, std::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
    for (const auto& armor : armors) {
        auto info = std::format("{:.2f} {} {}", armor.confidence, ARMOR_NAMES[armor.name],
                                ARMOR_TYPES[armor.type]);
        tools::draw_points(detection,
                           std::vector<cv::Point2f>(armor.points.begin(), armor.points.end()),
                           {0, 255, 0});
        tools::draw_text(detection, info, armor.center, {0, 255, 0});
    }
    if (use_roi_) {
        cv::rectangle(detection, effective_yolo_roi(configured_roi_, use_roi_, img.size()),
                      cv::Scalar(0, 255, 0), 2);
    }
    cv::resize(detection, detection, {}, 0.5, 0.5);
    cv::imshow("detection", detection);
}

std::list<Armor> YOLOV8::postprocess(double scale, const cv::Mat& output, const cv::Mat& bgr_img,
                                     int frame_count) {
    const auto roi = effective_yolo_roi(configured_roi_, use_roi_, bgr_img.size());
    if (roi.empty())
        return {};
    auto armors = parse(scale, output, bgr_img, frame_count,
                        {static_cast<float>(roi.x), static_cast<float>(roi.y)});
    if (debug_)
        draw_detections(bgr_img, armors, frame_count);
    return armors;
}

} // namespace app::auto_aim
