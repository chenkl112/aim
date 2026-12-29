#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <list>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "armor.hpp"
#include "tools/opencv_worker_guard.hpp"

namespace app::auto_aim {

// 基于 sp_vision_25 思路在 YOLO 候选框局部阈值分割两侧灯条，做亚像素级角点精修；
// 无法稳定匹配一对同色对称灯条时保持原 YOLO 关键点不变。
inline bool refine_armor_corners(Armor& armor, const cv::Mat& bgr_img, double threshold = 150.0,
                                 double max_angle_error = 45.0 * CV_PI / 180.0,
                                 double min_lightbar_ratio = 1.3, double max_lightbar_ratio = 22.0,
                                 double min_lightbar_length = 6.0, double max_side_ratio = 1.5) {
    if (bgr_img.empty() || bgr_img.type() != CV_8UC3)
        return false;

    const auto tl = armor.points[0];
    const auto tr = armor.points[1];
    const auto br = armor.points[2];
    const auto bl = armor.points[3];
    for (const auto& pt : armor.points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y))
            return false;
    }

    const float left_len = cv::norm(bl - tl);
    const float right_len = cv::norm(br - tr);
    const float avg_len = 0.5f * (left_len + right_len);
    if (!std::isfinite(avg_len) || avg_len < static_cast<float>(min_lightbar_length))
        return false;

    const auto lt2b = bl - tl;
    const auto rt2b = br - tr;
    const auto tl1 = (tl + bl) * 0.5f - lt2b;
    const auto bl1 = (tl + bl) * 0.5f + lt2b;
    const auto br1 = (tr + br) * 0.5f + rt2b;
    const auto tr1 = (tr + br) * 0.5f - rt2b;
    const auto tl2tr = tr1 - tl1;
    const auto bl2br = br1 - bl1;
    const auto top_mid = (tl1 + tr1) * 0.5f;
    const auto bot_mid = (bl1 + br1) * 0.5f;

    const std::vector<cv::Point2f> roi_pts = {
        top_mid - 0.75f * tl2tr,
        top_mid + 0.75f * tl2tr,
        bot_mid + 0.75f * bl2br,
        bot_mid - 0.75f * bl2br,
    };
    const cv::Rect image_bounds(0, 0, bgr_img.cols, bgr_img.rows);
    const cv::Rect bounding_box = cv::minAreaRect(roi_pts).boundingRect() & image_bounds;
    if (bounding_box.width < 6 || bounding_box.height < 6)
        return false;

    const cv::Mat armor_roi = bgr_img(bounding_box);
    cv::Mat gray_img;
    cv::Mat binary_img;
    std::vector<std::vector<cv::Point>> contours;
    {
        tools::OpenCVWorkerGuard cv_workers;
        cv::cvtColor(armor_roi, gray_img, cv::COLOR_BGR2GRAY);
        cv::threshold(gray_img, binary_img, threshold, 255, cv::THRESH_BINARY);
        cv::findContours(binary_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    }

    std::size_t lightbar_id = 0;
    std::list<Lightbar> lightbars;
    for (const auto& contour : contours) {
        if (contour.size() < 4)
            continue;
        const auto rotated_rect = cv::minAreaRect(contour);
        Lightbar lightbar(rotated_rect, lightbar_id);
        if (lightbar.angle_error >= max_angle_error || lightbar.ratio <= min_lightbar_ratio ||
            lightbar.ratio >= max_lightbar_ratio || lightbar.length <= min_lightbar_length)
            continue;
        if (lightbar.length < avg_len * 0.45 || lightbar.length > avg_len * 1.65)
            continue;

        // 灯条中心常过曝为纯白，采样轮廓外扩 2 px 光晕防止饱和白芯掩盖红/蓝通道。
        long long red_sum = 0;
        long long blue_sum = 0;
        long long samples = 0;
        for (const auto& pt : contour) {
            for (int dy = -2; dy <= 2; dy += 2) {
                const int sy = std::clamp(pt.y + dy, 0, armor_roi.rows - 1);
                const auto* row = armor_roi.ptr<cv::Vec3b>(sy);
                for (int dx = -2; dx <= 2; dx += 2) {
                    const int sx = std::clamp(pt.x + dx, 0, armor_roi.cols - 1);
                    blue_sum += row[sx][0];
                    red_sum += row[sx][2];
                    ++samples;
                }
            }
        }
        if (armor.color == Color::red && (blue_sum - red_sum) > samples * 15)
            continue;
        if (armor.color == Color::blue && (red_sum - blue_sum) > samples * 15)
            continue;
        lightbar.color = (blue_sum > red_sum) ? Color::blue : Color::red;
        lightbars.emplace_back(lightbar);
        ++lightbar_id;
    }

    if (lightbars.size() < 2)
        return false;

    const cv::Point2f roi_offset(static_cast<float>(bounding_box.x),
                                 static_cast<float>(bounding_box.y));
    const Lightbar* closest_left = nullptr;
    const Lightbar* closest_right = nullptr;
    float min_distance_left = std::numeric_limits<float>::max();
    float min_distance_right = std::numeric_limits<float>::max();
    for (const auto& lightbar : lightbars) {
        const float dist_left = cv::norm(tl - (lightbar.top + roi_offset)) +
                                cv::norm(bl - (lightbar.bottom + roi_offset));
        if (dist_left < min_distance_left) {
            min_distance_left = dist_left;
            closest_left = &lightbar;
        }
        const float dist_right = cv::norm(tr - (lightbar.top + roi_offset)) +
                                 cv::norm(br - (lightbar.bottom + roi_offset));
        if (dist_right < min_distance_right) {
            min_distance_right = dist_right;
            closest_right = &lightbar;
        }
    }

    const float max_endpoint_error = std::max(15.0f, 0.9f * avg_len);
    if (!closest_left || !closest_right || closest_left == closest_right ||
        closest_left->center.x >= closest_right->center.x ||
        (min_distance_left + min_distance_right) >= max_endpoint_error) {
        return false;
    }

    const double side_ratio = std::max(closest_left->length, closest_right->length) /
                              std::max(1.0, std::min(closest_left->length, closest_right->length));
    if (side_ratio > max_side_ratio)
        return false;

    const std::vector<cv::Point2f> refined = {
        closest_left->top + roi_offset,
        closest_right->top + roi_offset,
        closest_right->bottom + roi_offset,
        closest_left->bottom + roi_offset,
    };
    if (!cv::isContourConvex(refined) || std::abs(cv::contourArea(refined)) < 1.0)
        return false;

    std::copy(refined.begin(), refined.end(), armor.points.begin());
    armor.center = (refined[0] + refined[1] + refined[2] + refined[3]) * 0.25f;
    armor.pose_valid = false;
    return true;
}

} // namespace app::auto_aim
