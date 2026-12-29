#pragma once

#include "app/auto_aim/armor_geometry.hpp"
#include "app/auto_aim/target.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <list>
#include <optional>
#include <stdexcept>
#include <vector>

namespace task::ax650 {
struct PlateView {
    bool initialized = false, detected = false, fused = false;
    bool facing_camera = false, in_frame = false;
    int detection_index = -1;
    double confidence = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d prediction = Eigen::Vector3d::Zero();
    std::vector<cv::Point2f> points, predicted_points;
};
struct ArmorView {
    bool valid = false, observed = false;
    double horizon_s = .1, observation_age_s = 0;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Vector3d predicted_center = Eigen::Vector3d::Zero();
    std::array<PlateView, 4> plates;
    std::vector<int> detection_slots;
};

// 只读显示数据。未来轮廓投影到当前帧相机姿态，不预知未来云台运动或目标真值。
inline ArmorView armor_view(const std::optional<app::auto_aim::TargetSnapshot>& target,
                            const std::list<app::auto_aim::Armor>& detections,
                            const app::auto_aim::ArmorGeometry& geometry,
                            const Eigen::Matrix3d& world_to_camera,
                            const Eigen::Vector3d& camera_position, double horizon_s = .1,
                            int width = 640, int height = 480) {
    using namespace app::auto_aim;
    ArmorView result;
    result.horizon_s = horizon_s;
    result.detection_slots.assign(detections.size(), -1);
    if (!target || !target->valid() || !std::isfinite(horizon_s) || horizon_s < 0 ||
        horizon_s > 1 ||
        (target->armor_type != ArmorType::small && target->armor_type != ArmorType::big))
        return result;
    TargetSnapshot future;
    try {
        future = target->predicted(horizon_s);
    } catch (const std::invalid_argument&) {
        return result;
    }
    if (!future.valid())
        return result;
    result.valid = true;
    result.observed = target->observed;
    result.observation_age_s = std::max(
        0., target_time::seconds_between(target->timestamp(), target->observation_timestamp()));
    result.center = {target->state(target_state::X), target->state(target_state::Y),
                     target->state(target_state::Z)};
    result.predicted_center = {future.state(target_state::X), future.state(target_state::Y),
                               future.state(target_state::Z)};
    const auto now = target->armor_xyza_list(), predicted = future.armor_xyza_list();
    auto project = [&](const Eigen::Vector4d& armor) {
        const Eigen::Vector3d relative = armor.head<3>() - camera_position;
        if ((world_to_camera * relative).z() <= .05)
            return std::vector<cv::Point2f>{};
        auto points = geometry.reproject_armor(armor.head<3>(), armor.w(), target->armor_type);
        for (const auto& point : points)
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || std::abs(point.x) > 100000 ||
                std::abs(point.y) > 100000)
                return std::vector<cv::Point2f>{};
        return points;
    };
    for (std::size_t i = 0; i < now.size(); ++i) {
        auto& plate = result.plates[i];
        plate.initialized = true;
        plate.position = now[i].head<3>();
        plate.prediction = predicted[i].head<3>();
        const auto relative = plate.position - camera_position;
        plate.facing_camera =
            relative.x() * std::cos(now[i].w()) + relative.y() * std::sin(now[i].w()) > 0;
        plate.points = project(now[i]);
        plate.predicted_points = project(predicted[i]);
        if (!plate.points.empty()) {
            cv::Point2f center{};
            for (const auto& point : plate.points)
                center += point * .25f;
            plate.in_frame =
                center.x >= 0 && center.x < width && center.y >= 0 && center.y < height;
        }
    }
    std::vector<const Armor*> boxes;
    for (const auto& detection : detections)
        boxes.push_back(&detection);
    auto associate = [&](int slot, int index, bool fused) {
        auto& plate = result.plates[slot];
        plate.detected = true;
        plate.fused = fused;
        plate.confidence = boxes[index]->confidence;
        plate.detection_index = index;
        result.detection_slots[index] = slot;
    };
    if (target->observed && target->last_observed_armor >= 0 &&
        target->last_observed_armor < target->armor_count) {
        for (std::size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i]->pose_valid && boxes[i]->name == target->name) {
                associate(target->last_observed_armor, i, true);
                break;
            }
        }
    }
    struct Match {
        double distance;
        int slot, box;
    };
    std::vector<Match> candidates;
    for (std::size_t i = 0; i < now.size(); ++i) {
        const auto& plate = result.plates[i];
        if (plate.detected || !plate.in_frame || !plate.facing_camera)
            continue;
        cv::Point2f center{};
        for (const auto& point : plate.points)
            center += point * .25f;
        const double gate = std::max(12., .7 * cv::norm(plate.points[0] - plate.points[2]));
        for (std::size_t j = 0; j < boxes.size(); ++j) {
            if (result.detection_slots[j] >= 0 || boxes[j]->name != target->name)
                continue;
            const double distance = cv::norm(boxes[j]->center - center);
            if (std::isfinite(distance) && distance < gate)
                candidates.push_back({distance, static_cast<int>(i), static_cast<int>(j)});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.distance < b.distance; });
    for (const auto& match : candidates)
        if (!result.plates[match.slot].detected && result.detection_slots[match.box] < 0)
            associate(match.slot, match.box, false);
    return result;
}
} // namespace task::ax650
