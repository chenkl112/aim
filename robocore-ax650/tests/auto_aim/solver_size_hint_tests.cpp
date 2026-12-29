#include "app/auto_aim/config.hpp"
#include "app/auto_aim/solver.hpp"
#include "tools/math_tools.hpp"
#include "tools/tomlpp.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace app::auto_aim;

void require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

CalibrationConfig calibration() {
    CalibrationConfig config;
    config.R_camera2gimbal << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    config.camera_matrix << 1300, 0, 640, 0, 1300, 480, 0, 0, 1;
    return config;
}

Armor observation(Solver& projector, ArmorName name, ArmorType physical_type,
                  const Eigen::Vector3d& position, const Eigen::Vector3d& ypr) {
    const double half_width = physical_type == ArmorType::small ? .0675 : .115;
    const auto rotation = tools::rotation_matrix(ypr);
    std::vector<cv::Point3f> points;
    for (const auto& local : std::vector<Eigen::Vector3d>{{0, half_width, .028},
                                                        {0, -half_width, .028},
                                                        {0, -half_width, -.028},
                                                        {0, half_width, -.028}}) {
        const Eigen::Vector3d world = position + rotation * local;
        points.emplace_back(world.x(), world.y(), world.z());
    }
    Armor armor(1, 1.0f, {}, projector.world2pixel(points));
    armor.name = name;
    armor.type = armor_type_from_name(name);
    armor.color = Color::red;
    return armor;
}

void explicit_physical_size() {
    SolverConfig automatic_config;
    Solver automatic(calibration(), automatic_config);
    SolverConfig hinted_config;
    hinted_config.armor_size_hint = "small";
    Solver hinted(calibration(), hinted_config);
    const Eigen::Vector3d position{2.5, .2, .1};
    const Eigen::Vector3d orientation{.3, .4, .15};
    // 独立摆放的小装甲存在侧倾，无法提供平地车型尺寸证据；显式实物尺寸不受该安装假设限制。
    auto detection = observation(automatic, ArmorName::four, ArmorType::small, position,
                                 orientation);
    auto without_hint = detection;
    require(!automatic.solve_observation(without_hint),
            "Tilted standalone plate unexpectedly supplied an automatic size conclusion");
    require(hinted.solve_observation(detection), "Explicit small size did not resolve the plate");
    require(detection.pose_valid && detection.type == ArmorType::small,
            "Explicit small size did not produce a valid small-armor pose");
    require((detection.xyz_in_world - position).norm() < .002,
            "Explicit physical size biased the reconstructed position");
    const auto expected_rotation = tools::rotation_matrix(orientation);
    require((tools::rotation_matrix(detection.ypr_in_world) - expected_rotation).norm() < .001,
            "Explicit size hint changed the free PnP rotation to a fixed mounting model");
    require((detection.xyz_in_gimbal - position).norm() < .002 &&
                (tools::rotation_matrix(detection.ypr_in_gimbal) - expected_rotation).norm() < .001 &&
                detection.ypd_in_world.allFinite(),
            "Explicit size hint did not preserve synchronized finite pose caches");

    auto malformed = observation(automatic, ArmorName::four, ArmorType::small, position,
                                 {.3, .4, .15});
    malformed.points[0].x = std::numeric_limits<float>::quiet_NaN();
    require(!hinted.solve_observation(malformed), "Size hint accepted a nonfinite corner");
    malformed = observation(automatic, ArmorName::four, ArmorType::small, position,
                            {.3, .4, .15});
    malformed.points[0].y += 20;
    require(!hinted.solve_observation(malformed),
            "Size hint bypassed the unchanged maximum reprojection error");

    hinted_config.max_reprojection_error = 0;
    Solver uncapped(calibration(), hinted_config);
    require(uncapped.solve_observation(malformed) && malformed.pose_valid,
            "Disabling the reprojection limit still rejected a solvable pose");
    malformed.points[0].x = std::numeric_limits<float>::quiet_NaN();
    require(!uncapped.solve_observation(malformed) && !malformed.pose_valid,
            "Disabling the reprojection limit accepted a nonfinite corner");

    for (const auto name : {ArmorName::one, ArmorName::two, ArmorName::sentry}) {
        const auto known_type = armor_type_from_name(name);
        SolverConfig opposite_hint;
        opposite_hint.armor_size_hint = known_type == ArmorType::big ? "small" : "big";
        Solver solver(calibration(), opposite_hint);
        auto known = observation(automatic, name, known_type, position, {.3, CV_PI / 12, 0});
        require(solver.solve_observation(known) && known.type == known_type,
                "Operator hint overrode a target's known physical size");
        require((known.xyz_in_world - position).norm() < .005,
                "Known-size target retained an opposite-size distance");
    }
}

void rejects(const std::function<void()>& operation,
             const std::string& field = "solver.armor_size_hint") {
    try {
        operation();
    } catch (const std::invalid_argument& error) {
        require(std::string(error.what()).find(field) != std::string::npos,
                "Validation error did not identify " + field);
        return;
    }
    throw std::runtime_error("Invalid configuration was accepted for " + field);
}

void configuration(const std::string& source) {
    auto original = toml::parse_file(source);
    original["solver"].as_table()->erase("armor_size_hint");
    const auto path = std::filesystem::temp_directory_path() /
                      ("robocore-size-hint-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       ".toml");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{path};
    auto write = [&](const toml::table& table) {
        std::ofstream output(path);
        output << table;
        require(output.good(), "Could not write temporary size hint configuration");
    };
    write(original);
    require(load_solver_settings(path.string()).solver.armor_size_hint == "auto",
            "Missing size hint did not preserve automatic inference");
    for (const auto hint : {"auto", "small", "big"}) {
        auto config = original;
        config["solver"].as_table()->insert_or_assign("armor_size_hint", hint);
        write(config);
        require(load_solver_settings(path.string()).solver.armor_size_hint == hint,
                "Explicit size hint was not loaded");
    }
    for (const auto hint : {"", "Small", "unsupported"}) {
        auto config = original;
        config["solver"].as_table()->insert_or_assign("armor_size_hint", hint);
        write(config);
        rejects([&] { load_solver_settings(path.string()); });
        SolverConfig direct;
        direct.armor_size_hint = hint;
        rejects([&] { Solver solver(calibration(), direct); });
    }
    original["solver"].as_table()->insert_or_assign("armor_size_hint", true);
    write(original);
    rejects([&] { load_solver_settings(path.string()); });

    original = toml::parse_file(source);
    original["classifier"].as_table()->erase("input_gain");
    write(original);
    require(load_classifier_config(path.string()).input_gain == 1.0,
            "Missing digit gain changed the model's default input");
    for (const auto gain : {.25, 1.0, 4.0, 8.0}) {
        auto config = original;
        config["classifier"].as_table()->insert_or_assign("input_gain", gain);
        write(config);
        require(load_classifier_config(path.string()).input_gain == gain,
                "Explicit digit gain was not loaded");
    }
    for (const auto gain : {0.0, -1.0, 8.1, std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
        auto config = original;
        config["classifier"].as_table()->insert_or_assign("input_gain", gain);
        write(config);
        rejects([&] { load_classifier_config(path.string()); }, "classifier.input_gain");
        ClassifierConfig direct;
        direct.input_gain = gain;
        rejects([&] { validate(direct); }, "classifier.input_gain");
    }
    original["classifier"].as_table()->insert_or_assign("input_gain", true);
    write(original);
    rejects([&] { load_classifier_config(path.string()); }, "classifier.input_gain");
    original["classifier"].as_table()->insert_or_assign("input_gain", "bright");
    write(original);
    rejects([&] { load_classifier_config(path.string()); }, "classifier.input_gain");

    original = toml::parse_file(source);
    original["camera"].as_table()->erase("gain_db");
    write(original);
    require(!load_auto_aim_config(path.string()).camera.gain_db.has_value(),
            "Missing camera gain did not preserve automatic/device-default gain");
    for (const auto gain : {0.0, 16.98, 48.0}) {
        auto config = original;
        config["camera"].as_table()->insert_or_assign("gain_db", gain);
        write(config);
        const auto loaded = load_auto_aim_config(path.string()).camera.gain_db;
        require(loaded && *loaded == gain, "Explicit camera gain was not preserved");
    }
    for (const auto gain : {-1.0, 49.0, std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
        auto config = original;
        config["camera"].as_table()->insert_or_assign("gain_db", gain);
        write(config);
        rejects([&] { load_auto_aim_config(path.string()); }, "camera.gain_db");
        auto direct = load_auto_aim_config(source).camera;
        direct.gain_db = gain;
        rejects([&] { io::validate(direct); }, "camera.gain_db");
    }
    original["camera"].as_table()->insert_or_assign("gain_db", true);
    write(original);
    rejects([&] { load_auto_aim_config(path.string()); }, "camera.gain_db");
    original["camera"].as_table()->insert_or_assign("gain_db", "high");
    write(original);
    rejects([&] { load_auto_aim_config(path.string()); }, "camera.gain_db");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected a baseline TOML configuration path");
        explicit_physical_size();
        configuration(argv[1]);
        std::cout << "PASS size hint, unchanged geometry gates, known sizes, digit/camera gain validation\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
