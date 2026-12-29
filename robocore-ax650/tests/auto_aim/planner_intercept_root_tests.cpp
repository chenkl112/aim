#include "app/auto_aim/config.hpp"
#include "app/auto_aim/planner/planner.hpp"
#include "app/auto_aim/target.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace app::auto_aim;
using namespace std::chrono_literals;

void require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct Scenario {
    const char* name;
    int count;
    double distance, bearing, phase, yaw_speed, vx, vy, vz, radius_difference, height_difference;
};

TargetSnapshot snapshot(const Scenario& scenario, TargetClock::time_point stamp, int frame) {
    const double time = frame * DT;
    TargetSnapshot target;
    target.state << scenario.distance * std::cos(scenario.bearing) + scenario.vx * time,
        scenario.vx, scenario.distance * std::sin(scenario.bearing) + scenario.vy * time,
        scenario.vy, .1 + scenario.vz * time, scenario.vz,
        scenario.bearing + scenario.phase + scenario.yaw_speed * time, scenario.yaw_speed,
        .2, scenario.radius_difference, scenario.height_difference;
    target.armor_count = scenario.count;
    target.observed = true;
    target.name = ArmorName::four;
    target.armor_type = scenario.count == 2 ? ArmorType::big : ArmorType::small;
    target.state_time = target.observation_time = stamp;
    return target;
}

struct Reference {
    int id;
    double time;
    Eigen::Vector4d armor;
    Eigen::Vector2d angles;
};

// 独立参考：固定 [0,2] 秒括区，执行 60 次纯二分；不使用生产路径的扩区、
// 单装甲采样、插值或提前停止。下列有效场景在该区间只有一个低抛拦截根。
std::optional<Reference> oracle(const TargetSnapshot& target, double bullet_speed,
                                const PlannerConfig& config, bool* roots_exist = nullptr) {
    if (roots_exist)
        *roots_exist = false;
    double best_distance = std::numeric_limits<double>::infinity();
    std::optional<Reference> reference;
    for (int id = 0; id < target.armor_count; ++id) {
        auto flight = [&](double time) {
            const auto armor = target.armor_xyza_list(time).at(id);
            return tools::Trajectory(bullet_speed, armor.head<2>().norm(), armor.z());
        };
        double lo = 0, hi = 2;
        const auto first = flight(lo), last = flight(hi);
        if (first.unsolvable || last.unsolvable || last.fly_time > hi)
            continue;
        bool valid = true;
        for (int iteration = 0; iteration < 60; ++iteration) {
            const double mid = (lo + hi) * .5;
            const auto candidate = flight(mid);
            if (candidate.unsolvable) {
                valid = false;
                break;
            }
            if (candidate.fly_time > mid)
                lo = mid;
            else
                hi = mid;
        }
        if (!valid)
            continue;
        const double time = (lo + hi) * .5;
        const auto armor = target.armor_xyza_list(time).at(id);
        const auto trajectory = flight(time);
        if (!trajectory.unsolvable && roots_exist)
            *roots_exist = true;
        const double distance = armor.head<2>().norm();
        if (trajectory.unsolvable || armor.x() * std::cos(armor.w()) +
                                             armor.y() * std::sin(armor.w()) <= 0 ||
            distance >= best_distance)
            continue;
        require(std::abs(trajectory.fly_time - time) < 1e-10,
                "Independent bisection did not converge to its reference root");
        best_distance = distance;
        reference = Reference{id,
                              time,
                              armor,
                              {tools::limit_rad(std::atan2(armor.y(), armor.x()) +
                                                config.yaw_offset),
                               -trajectory.pitch - config.pitch_offset}};
    }
    return reference;
}

void compare_valid_roots(const char* path) {
    const auto config = load_planner_config(path);
    const auto t0 = TargetClock::now() + 1s;
    const std::array scenarios{
        Scenario{"static4", 4, 3., .13, .17, 0., 0., 0., 0., .08, .1},
        Scenario{"static2", 2, 3., -.2, .17, 0., 0., 0., 0., 0., 0.},
        Scenario{"linear4", 4, 3., .2, .13, 0., 1.1, -.4, .1, .08, .1},
        Scenario{"linear2", 2, 3., -.4, .23, 0., -1.5, .4, -.02, 0., 0.},
        Scenario{"near4", 4, .8, .3, .45, 2., .1, .1, 0., .08, .1},
        Scenario{"far4", 4, 8., 3.1, .12, 2., 0., .1, -.03, .08, .1},
        Scenario{"fast4", 4, 3., -.7, .17, 30., 0., 0., 0., .08, .1},
        Scenario{"approaching4", 4, 5., 0., .17, 1.3, -8., 0., .02, .08, .1},
        Scenario{"receding4", 4, 3., 0., .17, -2., 5., 0., -.02, .08, .1},
        Scenario{"near2", 2, 1., -.2, .3, -4., 0., 0., 0., 0., 0.},
        Scenario{"far2", 2, 8., .4, .2, 2.3, 0., 0., 0., 0., 0.},
        Scenario{"yaw_wrap4", 4, 3., 3.13, .17, 2., -.5, .05, 0., .08, .1}};
    int checked = 0, controlled = 0;
    double maximum_time_error = 0, maximum_position_error = 0, maximum_angle_error = 0;
    auto check = [&](Planner& planner, const TargetSnapshot& target,
                     TargetClock::time_point stamp, const std::string& context) {
        const double delay = std::abs(target.state[target_state::YawRate]) > config.decision_speed
                                 ? config.high_speed_delay_time
                                 : config.low_speed_delay_time;
        bool roots_exist = false;
        const auto expected = oracle(target.predicted(delay), 20, config, &roots_exist);
        const auto plan = planner.plan(target, 20, stamp);
        if (!expected) {
            // 两装甲在各自的到达时刻可能同时背向云台；仍必须保持可见性门控。
            require(!plan.control && !plan.fire && planner.debug_armor_id == -1 &&
                        plan.reason == (roots_exist ? StopReason::no_visible_armor
                                                   : StopReason::ballistic_unreachable),
                    "Interpolation accepted a root without a visible interception: " + context);
            ++checked;
            return;
        }
        const double time_error = std::abs(planner.debug_flight_time - expected->time);
        const double position_error =
            (planner.debug_xyza.head<3>() - expected->armor.head<3>()).norm();
        require(planner.debug_armor_id == expected->id,
                "Interpolation selected a different physical plate: " + context);
        require(time_error < 1e-6, "Interpolation changed interception time: " + context);
        // debug_flight_time 为该位置的飞行时间，采样时刻与它仍允许原1e-7秒根残差。
        // 朝向/位置误差按快照的速度传播这项时间容差，而不是放宽生产求根门限。
        const double sample_time_bound = time_error + 1e-7;
        const double radius = std::max(std::abs(target.state[target_state::Radius]),
                                       std::abs(target.state[target_state::Radius] +
                                                target.state[target_state::RadiusDifference]));
        const double linear_speed = Eigen::Vector3d(target.state[target_state::Vx],
                                                    target.state[target_state::Vy],
                                                    target.state[target_state::Vz]).norm();
        const double angular_speed = std::abs(target.state[target_state::YawRate]);
        require(position_error <= (linear_speed + radius * angular_speed) * sample_time_bound +
                                      1e-8 &&
                    std::abs(tools::limit_rad(planner.debug_xyza.w() - expected->armor.w())) <=
                        angular_speed * sample_time_bound + 1e-8,
                "Interpolation changed the intercepted armor pose: " + context);
        maximum_time_error = std::max(maximum_time_error, time_error);
        maximum_position_error = std::max(maximum_position_error, position_error);
        if (plan.control) {
            const double angle_error =
                std::hypot(tools::limit_rad(plan.target_yaw - expected->angles.x()),
                           plan.target_pitch - expected->angles.y());
            require(angle_error < 1e-5, "Interpolation changed physical aim angles: " + context);
            maximum_angle_error = std::max(maximum_angle_error, angle_error);
            ++controlled;
        }
        ++checked;
    };
    for (const auto& scenario : scenarios) {
        Planner planner(path);
        planner.set_profiling_enabled(true);
        for (int frame = 0; frame < 20; ++frame) {
            const auto stamp = t0 + frame * 10ms;
            check(planner, snapshot(scenario, stamp, frame), stamp,
                  std::string(scenario.name) + " frame=" + std::to_string(frame));
        }
    }
    // 确定性随机场景补充不同相位、方位、速度及异高/异半径组合，避免只覆盖规则网格。
    std::mt19937_64 random(0x65027);
    auto between = [&](double low, double high) {
        return std::uniform_real_distribution<double>(low, high)(random);
    };
    Planner randomized(path);
    for (int sample = 0; sample < 256; ++sample) {
        const Scenario scenario{"random", sample % 2 ? 2 : 4,
                                between(.8, 10.), between(-CV_PI, CV_PI),
                                between(-CV_PI, CV_PI), between(-30., 30.),
                                between(-5., 5.), between(-1., 1.), between(-.05, .05),
                                between(-.05, .1), between(-.1, .1)};
        const auto stamp = t0 + sample * 10ms;
        check(randomized, snapshot(scenario, stamp, 0), stamp,
              "random sample=" + std::to_string(sample));
    }
    require(controlled > 0, "Root fixture never exercised an actual control plan");
    std::cout << "checked=" << checked << " controlled=" << controlled
              << " max_time_error_s=" << maximum_time_error
              << " max_position_error_m=" << maximum_position_error
              << " max_angle_error_rad=" << maximum_angle_error << '\n';
}

void rejects_failed_roots(const char* path) {
    const auto stamp = TargetClock::now();
    const Scenario runaway{"runaway", 4, 3., 0., .17, 0., 30., 0., 0., .08, .1};
    std::array<TargetSnapshot, 3> impossible{
        snapshot(runaway, stamp, 0), snapshot(runaway, stamp, 0), snapshot(runaway, stamp, 0)};
    impossible[1].state[target_state::Vx] = 0;
    impossible[1].state[target_state::Z] = 100;
    impossible[2].state[target_state::Vx] = 0;
    impossible[2].state[target_state::X] = 1000;
    for (const auto& target : impossible) {
        Planner planner(path);
        planner.set_profiling_enabled(true);
        const auto plan = planner.plan(target, 20, stamp);
        require(!plan.control && !plan.fire &&
                    plan.reason == StopReason::ballistic_unreachable &&
                    planner.debug_armor_id == -1,
                "Unreachable root was accepted without convergence");
        for (float value : {plan.yaw, plan.pitch, plan.yaw_vel, plan.pitch_vel,
                            plan.yaw_acc, plan.pitch_acc})
            require(value == 0, "Failed interception retained an active command");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected config path");
        compare_valid_roots(argv[1]);
        rejects_failed_roots(argv[1]);
        std::cout << "PASS safeguarded interpolation against independent interception oracle\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
