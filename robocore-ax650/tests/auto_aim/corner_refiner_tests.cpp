#include "app/auto_aim/armor.hpp"
#include "app/auto_aim/corner_refiner.hpp"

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

const cv::Scalar red_halo(0, 0, 255);
const cv::Scalar blue_halo(255, 0, 0);
const cv::Scalar white_core(255, 255, 255);

// 白色过曝灯芯 + 彩色光晕；阈值分割只保留灯芯，颜色需要从光晕采样。
void draw_lightbar(cv::Mat& image, int cx, int top, int bottom, const cv::Scalar& halo) {
    constexpr int core_half_width = 1;
    constexpr int halo_pixels = 3;
    cv::rectangle(image, {cx - core_half_width - halo_pixels, top - halo_pixels},
                  {cx + core_half_width + halo_pixels, bottom + halo_pixels}, halo, cv::FILLED);
    cv::rectangle(image, {cx - core_half_width, top}, {cx + core_half_width, bottom},
                  white_core, cv::FILLED);
}

Armor make_armor(const std::array<cv::Point2f, 4>& corners, Color color = Color::red) {
    std::vector<cv::Point2f> points(corners.begin(), corners.end());
    return Armor(color == Color::red ? 1 : 0, 1.0f, cv::Rect(), points);
}

void require_points(const Armor& armor, const std::array<cv::Point2f, 4>& expected,
                    float tolerance = 1.5f) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(cv::norm(armor.points[i] - expected[i]) < tolerance,
                "Refined corner differs from the physical lightbar endpoint");
    }
}

void roi_clamped_at_image_edge() {
    cv::Mat image(120, 160, CV_8UC3, cv::Scalar::all(0));
    draw_lightbar(image, 6, 2, 26, red_halo);
    draw_lightbar(image, 60, 2, 26, red_halo);
    const std::array<cv::Point2f, 4> corners = {
        cv::Point2f(6, 2), cv::Point2f(60, 2),
        cv::Point2f(60, 26), cv::Point2f(6, 26)};
    auto armor = make_armor(corners);
    armor.pose_valid = true;
    // 延展 ROI 会越过上边界和左边界，必须裁剪而不是整体拒绝这一帧。
    require(refine_armor_corners(armor, image),
            "Armor whose refinement ROI touches the image edge was rejected");
    for (const auto& point : armor.points) {
        require(point.x >= 0.f && point.x <= static_cast<float>(image.cols) &&
                    point.y >= 0.f && point.y <= static_cast<float>(image.rows),
                "Refined corner lies outside the image");
    }
    require_points(armor, corners);
    require(!armor.pose_valid, "Corner refinement kept a stale solved pose valid");
}

void lightbar_length_ratio_gate() {
    cv::Mat mismatched(160, 160, CV_8UC3, cv::Scalar::all(0));
    draw_lightbar(mismatched, 20, 8, 20, red_halo);   // length 12
    draw_lightbar(mismatched, 60, 2, 26, red_halo);   // length 24
    const std::array<cv::Point2f, 4> mismatched_corners = {
        cv::Point2f(20, 8), cv::Point2f(60, 2),
        cv::Point2f(60, 26), cv::Point2f(20, 20)};
    auto armor = make_armor(mismatched_corners);
    const auto original = armor.points;
    require(!refine_armor_corners(armor, mismatched),
            "Lightbar length ratio above max_side_ratio was accepted");
    for (std::size_t i = 0; i < original.size(); ++i)
        require(cv::norm(armor.points[i] - original[i]) < 1e-6f,
                "Rejected refinement changed the original YOLO corners");

    cv::Mat matched(160, 160, CV_8UC3, cv::Scalar::all(0));
    draw_lightbar(matched, 20, 20, 40, red_halo);   // length 20
    draw_lightbar(matched, 60, 18, 42, red_halo);   // length 24
    const std::array<cv::Point2f, 4> matched_corners = {
        cv::Point2f(20, 20), cv::Point2f(60, 18),
        cv::Point2f(60, 42), cv::Point2f(20, 40)};
    auto accepted = make_armor(matched_corners);
    require(refine_armor_corners(accepted, matched),
            "Lightbars within the length ratio gate were rejected");
    require_points(accepted, matched_corners);
}

void white_core_red_halo_color() {
    cv::Mat red_image(160, 160, CV_8UC3, cv::Scalar::all(0));
    draw_lightbar(red_image, 20, 8, 32, red_halo);
    draw_lightbar(red_image, 60, 8, 32, red_halo);
    const std::array<cv::Point2f, 4> corners = {
        cv::Point2f(20, 8), cv::Point2f(60, 8),
        cv::Point2f(60, 32), cv::Point2f(20, 32)};
    auto red_armor = make_armor(corners, Color::red);
    require(refine_armor_corners(red_armor, red_image),
            "Saturated white core with red halo was not recognized as a red lightbar");
    require_points(red_armor, corners);

    cv::Mat blue_image(160, 160, CV_8UC3, cv::Scalar::all(0));
    draw_lightbar(blue_image, 20, 8, 32, blue_halo);
    draw_lightbar(blue_image, 60, 8, 32, blue_halo);
    auto mismatched_color = make_armor(corners, Color::red);
    const auto original = mismatched_color.points;
    require(!refine_armor_corners(mismatched_color, blue_image),
            "Blue halo was accepted for a red armor candidate");
    for (std::size_t i = 0; i < original.size(); ++i)
        require(cv::norm(mismatched_color.points[i] - original[i]) < 1e-6f,
                "Rejected color check changed the original corners");
}
} // namespace

int main() {
    try {
        roi_clamped_at_image_edge();
        lightbar_length_ratio_gate();
        white_core_red_halo_color();
        std::cout << "PASS corner refiner ROI clamp, length ratio gate and halo color\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
