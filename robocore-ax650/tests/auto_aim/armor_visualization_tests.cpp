#include "regression_fixtures.hpp"
#include "task/ax650_visualization.hpp"
#include <iostream>

using namespace auto_aim_test;
int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected config path");
        auto config = load_auto_aim_config(argv[1]);
        config.calibration.R_gimbal2imubody.setIdentity();
        config.calibration.R_camera2gimbal << 0, 0, 1, -1, 0, 0, 0, -1, 0;
        config.calibration.t_camera2gimbal = {.22, 0, .035};
        config.calibration.distort_coeffs.setZero();
        config.calibration.camera_matrix << 772.9469, 0, 320, 0, 772.9469, 240, 0, 0, 1;
        ArmorGeometry geometry(config.calibration, config.solver.max_balance_pitch);
        const auto camera = config.calibration.t_camera2gimbal;
        const Eigen::Matrix3d projection = config.calibration.R_camera2gimbal.transpose();
        auto snapshot = world_snapshot(Clock::now());
        snapshot.state[target_state::X] = 3;
        snapshot.state[target_state::Vx] = .2;
        snapshot.state[target_state::Vy] = -.1;
        snapshot.state[target_state::Yaw] = .3;
        snapshot.state[target_state::YawRate] = 5;
        snapshot.state[target_state::RadiusDifference] = .03;
        snapshot.state[target_state::HeightDifference] = .02;
        snapshot.observed = true;
        snapshot.last_observed_armor = 0;
        const auto original = snapshot.state;
        const auto poses = snapshot.armor_xyza_list();
        std::list<Armor> detections;
        for (int i : {0, 3}) {
            auto corners =
                geometry.reproject_armor(poses[i].head<3>(), poses[i].w(), snapshot.armor_type);
            Armor armor(0, .95f, {}, corners);
            armor.name = snapshot.name;
            armor.pose_valid = i == 0;
            detections.push_back(armor);
        }
        auto view = task::ax650::armor_view(snapshot, detections, geometry, projection, camera);
        require(view.valid && view.observed, "Valid target missing from visualization");
        require(view.plates[0].fused && view.detection_slots[0] == 0,
                "Accepted tracker observation lost its true armor index");
        require(view.plates[3].detected && !view.plates[3].fused && view.detection_slots[1] == 3,
                "Other visible detection was not associated separately from fusion");
        require(!view.plates[1].detected && !view.plates[2].detected,
                "Unobserved model plates were fabricated as detections");
        for (int i = 0; i < 4; ++i) {
            const double angle = .3 + .5 + i * CV_PI / 2;
            const double radius = i % 2 ? .23 : .2;
            const Eigen::Vector3d expected{3.02 - radius * std::cos(angle),
                                           -.01 - radius * std::sin(angle),
                                           snapshot.state[target_state::Z] + (i % 2 ? .02 : 0)};
            require((view.plates[i].prediction - expected).norm() < 1e-10,
                    "Prediction does not preserve per-plate radius/height and 100ms horizon");
            require(view.plates[i].predicted_points.size() == 4, "Future plate contour is missing");
        }
        require((snapshot.state - original).norm() == 0, "Visualization mutated the tracker");
        snapshot.observed = false;
        view = task::ax650::armor_view(snapshot, {}, geometry, projection, camera);
        for (const auto& plate : view.plates)
            require(!plate.detected && !plate.fused, "Coasting was reported as a new observation");
        snapshot.armor_count = 2;
        view = task::ax650::armor_view(snapshot, {}, geometry, projection, camera);
        require(!view.plates[2].initialized && !view.plates[3].initialized,
                "Two-plate target was expanded into four fake plates");
        view = task::ax650::armor_view({}, detections, geometry, projection, camera);
        require(!view.valid && view.detection_slots[0] == -1, "Missing target retained a model");
        for (const auto& plate : view.plates)
            require(!plate.initialized && plate.points.empty(), "Missing target retained contours");
        snapshot.state[target_state::X] = -3;
        view = task::ax650::armor_view(snapshot, {}, geometry, projection, camera);
        for (int i = 0; i < 2; ++i)
            require(view.plates[i].points.empty(),
                    "Behind-camera plate was projected into the image");

        auto tracked = world_target(Clock::now());
        require(tracked.snapshot().last_observed_armor == 0, "New track has no reference armor");
        const auto side = tracked.armor_xyza_list()[3];
        Armor measured(0, 1, {}, {{0, 0}, {1, 0}, {1, 1}, {0, 1}});
        measured.xyz_in_world = side.head<3>();
        measured.ypr_in_world = {side.w(), 0, 0};
        measured.ypd_in_world = tools::xyz2ypd(measured.xyz_in_world);
        require(tracked.update(measured) && tracked.snapshot().last_observed_armor == 3,
                "Successful association index was not retained");
        measured.xyz_in_world.x() += 10;
        require(!tracked.update(measured) && tracked.snapshot().last_observed_armor == 3,
                "Rejected detection changed the last fused armor");
        std::cout << "PASS four-plate evidence, forecast, projection, missing/stale model and "
                     "association\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
