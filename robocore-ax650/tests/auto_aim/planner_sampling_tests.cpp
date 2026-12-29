#include "app/auto_aim/planner/planner.hpp"
#include "app/auto_aim/target.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace app::auto_aim;
using namespace std::chrono_literals;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

TargetSnapshot snapshot(TargetClock::time_point stamp, int count = 4) {
    TargetSnapshot result;
    result.state << 3.0, .4, .2, -.1, .1, .02, 3.13, 2.0, .2, .08, .1;
    result.armor_count = count;
    result.observed = true;
    result.name = ArmorName::four;
    result.armor_type = ArmorType::small;
    result.state_time = result.observation_time = stamp;
    return result;
}

void sampling_equivalence() {
    const auto stamp = TargetClock::time_point{} + 100s;
    for (int count : {2, 4}) {
        for (int sample = 0; sample < 128; ++sample) {
            auto target = snapshot(stamp, count);
            target.state[target_state::X] = .8 + sample * .031;
            target.state[target_state::Y] = -.7 + sample * .013;
            target.state[target_state::Z] = -.1 + sample * .007;
            target.state[target_state::Vx] = .02 * sample - 1;
            target.state[target_state::Vy] = .01 * sample - .4;
            target.state[target_state::Vz] = .001 * sample;
            target.state[target_state::Yaw] = sample % 2 ? -3.1415 : 3.1415;
            target.state[target_state::YawRate] = sample * .1 - 6;
            target.state[target_state::Radius] = .1 + sample * .001;
            target.state[target_state::RadiusDifference] = -.03 + sample * .0007;
            target.state[target_state::HeightDifference] = -.08 + sample * .001;
            const auto original = target;
            for (double dt : {-.51, -.1, -.000001, 0., .000001, .01, .37, .51}) {
                const auto list = target.armor_xyza_list(dt);
                require(list.size() == static_cast<std::size_t>(count),
                        "List fixture unexpectedly rejected valid sampling");
                for (int id = 0; id < count; ++id) {
                    const auto point = target.armor_xyza(id, dt);
                    require(point && (point->array() == list[id].array()).all(),
                            "Single-armor sampler changed existing geometric arithmetic");
                }
            }
            require((target.state.array() == original.state.array()).all() &&
                        target.state_time == original.state_time &&
                        target.observation_time == original.observation_time,
                    "Sampling mutated the target snapshot or observation time");
        }
    }
}

void sampling_validation() {
    const auto stamp = TargetClock::time_point{} + 100s;
    auto target = snapshot(stamp);
    require(!target.armor_xyza(4) &&
                !target.armor_xyza(std::numeric_limits<std::size_t>::max()),
            "Invalid physical armor index was accepted");
    for (int count : {-1, 0, 1, 3, 5}) {
        target.armor_count = count;
        require(target.armor_xyza_list().empty() && !target.armor_xyza(0),
                "Single sampler did not preserve invalid model rejection");
    }
    target = snapshot(stamp);
    for (double dt : {std::numeric_limits<double>::quiet_NaN(),
                      std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()}) {
        require(target.armor_xyza_list(dt).empty() && !target.armor_xyza(0, dt),
                "Single sampler did not preserve nonfinite offset rejection");
    }
    target.state[target_state::X] = std::numeric_limits<double>::quiet_NaN();
    require(target.armor_xyza_list().empty() && !target.armor_xyza(0),
            "Single sampler accepted a nonfinite state");

    // 列表接口允许诊断尚未收敛的半径；单点接口必须保持相同语义。
    target = snapshot(stamp);
    target.state[target_state::Radius] = .01;
    target.state[target_state::RadiusDifference] = -.2;
    const auto diagnostic = target.armor_xyza_list(.1);
    for (std::size_t id = 0; id < diagnostic.size(); ++id) {
        const auto point = target.armor_xyza(id, .1);
        require(point && (point->array() == diagnostic[id].array()).all(),
                "Single sampler added an incompatible physical-radius gate");
    }

    for (const auto boundary : {TargetClock::time_point::max(), TargetClock::time_point::min()}) {
        target = snapshot(boundary);
        const double dt = boundary == TargetClock::time_point::max() ? 1.0 : -1.0;
        bool list_threw = false, single_threw = false;
        try {
            (void)target.armor_xyza_list(dt);
        } catch (const std::invalid_argument&) {
            list_threw = true;
        }
        try {
            (void)target.armor_xyza(0, dt);
        } catch (const std::invalid_argument&) {
            single_threw = true;
        }
        require(list_threw && single_threw,
                "Single sampler changed timestamp-overflow rejection");
    }
}

std::array<float, 8> values(const Plan& plan) {
    return {plan.target_yaw, plan.target_pitch, plan.yaw, plan.yaw_vel, plan.yaw_acc,
            plan.pitch, plan.pitch_vel, plan.pitch_acc};
}

void profiling_preserves_plans(const char* config) {
    Planner disabled(config), enabled(config);
    enabled.set_profiling_enabled(true);
    const auto t0 = TargetClock::now();
    int controlled = 0;
    for (int count : {2, 4}) {
        for (int frame = 0; frame < 20; ++frame) {
            const auto stamp = t0 + frame * 10ms;
            auto target = snapshot(stamp, count);
            target.state[target_state::Yaw] += frame * .02;
            const auto plain = disabled.plan(target, 20, stamp);
            const auto measured = enabled.plan(target, 20, stamp);
            require(plain.control == measured.control && plain.fire == measured.fire &&
                        plain.reason == measured.reason,
                    "Profiling changed planning status");
            const auto a = values(plain), b = values(measured);
            for (std::size_t i = 0; i < a.size(); ++i)
                require(std::abs(a[i] - b[i]) <= 1e-6,
                        "Profiling changed a planning output");
            const auto& profile = enabled.profile();
            require(profile.aim_calls > 0 && profile.trajectory_evaluations > 0 &&
                        profile.root_iterations > 0 && profile.total_ms >= 0 &&
                        profile.reference_ms >= 0 && profile.yaw_iterations <= 100 &&
                        profile.pitch_iterations <= 100,
                    "Valid-target profiling did not describe actual work");
            const auto& off = disabled.profile();
            require(off.total_ms == 0 && off.reference_ms == 0 && off.aim_calls == 0 &&
                        off.yaw_iterations == 0 && off.pitch_iterations == 0,
                    "Disabled profiling retained timing or work counters");
            controlled += measured.control;
        }
    }
    require(controlled > 0, "Profiling fixture never exercised a valid control plan");
    const auto empty = enabled.plan(std::nullopt, 20, t0);
    const auto& cleared = enabled.profile();
    require(empty.reason == StopReason::no_target && cleared.reference_ms == 0 &&
                cleared.yaw_mpc_ms == 0 && cleared.pitch_mpc_ms == 0 &&
                cleared.rollout_ms == 0 && cleared.aim_calls == 0 &&
                cleared.trajectory_evaluations == 0 && cleared.root_iterations == 0 &&
                cleared.yaw_iterations == 0 && cleared.pitch_iterations == 0,
            "Early return exposed previous target's profiling values");
    enabled.set_profiling_enabled(false);
    (void)enabled.plan(snapshot(t0), 20, t0);
    require(enabled.profile().total_ms == 0 && enabled.profile().aim_calls == 0,
            "Disabling profiling did not stop timing and counter collection");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected config path");
        sampling_equivalence();
        sampling_validation();
        profiling_preserves_plans(argv[1]);
        std::cout << "PASS single-armor sampling equivalence and planner profiling\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
