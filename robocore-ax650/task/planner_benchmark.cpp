#include "app/auto_aim/planner/planner.hpp"
#include "app/auto_aim/target.hpp"
#include "tools/logger.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace app::auto_aim;
using namespace std::chrono_literals;

struct Scenario {
    const char* name;
    int count;
    double distance;
    double yaw_speed;
    double vx;
    double vy;
    double radius_difference;
    double height_difference;
};

TargetSnapshot sample(const Scenario& scenario, TargetClock::time_point stamp, int frame) {
    const double time = frame * DT;
    TargetSnapshot target;
    target.state << scenario.distance + scenario.vx * time, scenario.vx,
        .1 + scenario.vy * time, scenario.vy, .1, 0., 3.13 + scenario.yaw_speed * time,
        scenario.yaw_speed, .2, scenario.radius_difference, scenario.height_difference;
    target.armor_count = scenario.count;
    target.observed = true;
    target.name = ArmorName::four;
    target.armor_type = scenario.count == 2 ? ArmorType::big : ArmorType::small;
    target.state_time = target.observation_time = stamp;
    return target;
}

double quantile(const std::vector<double>& sorted, double fraction) {
    return sorted[static_cast<std::size_t>((sorted.size() - 1) * fraction)];
}

void benchmark(const char* config, int frames, const Scenario& scenario) {
    Planner planner(config);
#ifdef ROBOCORE_PLANNER_PROFILE_API
    planner.set_profiling_enabled(true);
    PlannerProfile sum, maximum;
#endif
    std::vector<double> elapsed;
    elapsed.reserve(frames);
    std::map<std::string, int> reasons;
    int controlled = 0;
    const auto t0 = TargetClock::now() + 1s;
    constexpr int warmup = 20;
    for (int frame = -warmup; frame < frames; ++frame) {
        const auto stamp = t0 + std::chrono::duration_cast<TargetClock::duration>(
            std::chrono::duration<double>(frame * DT));
        const auto target = sample(scenario, stamp, frame);
        const auto start = TargetClock::now();
        const auto plan = planner.plan(target, 20, stamp);
        const double ms =
            std::chrono::duration<double, std::milli>(TargetClock::now() - start).count();
        if (frame < 0)
            continue;
        elapsed.push_back(ms);
        ++reasons[stop_reason_name(plan.reason)];
        controlled += plan.control;
#ifdef ROBOCORE_PLANNER_PROFILE_API
        const auto& profile = planner.profile();
        sum.reference_ms += profile.reference_ms;
        sum.yaw_mpc_ms += profile.yaw_mpc_ms;
        sum.pitch_mpc_ms += profile.pitch_mpc_ms;
        sum.rollout_ms += profile.rollout_ms;
        sum.yaw_iterations += profile.yaw_iterations;
        sum.pitch_iterations += profile.pitch_iterations;
        sum.aim_calls += profile.aim_calls;
        sum.trajectory_evaluations += profile.trajectory_evaluations;
        sum.root_iterations += profile.root_iterations;
        maximum.yaw_iterations = std::max(maximum.yaw_iterations, profile.yaw_iterations);
        maximum.pitch_iterations = std::max(maximum.pitch_iterations, profile.pitch_iterations);
#endif
    }
    double total = 0;
    for (double ms : elapsed)
        total += ms;
    std::sort(elapsed.begin(), elapsed.end());
    std::cout << std::setprecision(9) << "{\"scenario\":\"" << scenario.name
              << "\",\"frames\":" << frames << ",\"controlled\":" << controlled
              << ",\"mean_ms\":" << total / frames << ",\"p50_ms\":" << quantile(elapsed, .5)
              << ",\"p95_ms\":" << quantile(elapsed, .95)
              << ",\"max_ms\":" << elapsed.back();
#ifdef ROBOCORE_PLANNER_PROFILE_API
    std::cout << ",\"reference_mean_ms\":" << sum.reference_ms / frames
              << ",\"yaw_mpc_mean_ms\":" << sum.yaw_mpc_ms / frames
              << ",\"pitch_mpc_mean_ms\":" << sum.pitch_mpc_ms / frames
              << ",\"rollout_mean_ms\":" << sum.rollout_ms / frames
              << ",\"yaw_iterations_mean\":" << double(sum.yaw_iterations) / frames
              << ",\"pitch_iterations_mean\":" << double(sum.pitch_iterations) / frames
              << ",\"yaw_iterations_max\":" << maximum.yaw_iterations
              << ",\"pitch_iterations_max\":" << maximum.pitch_iterations
              << ",\"aim_calls_mean\":" << double(sum.aim_calls) / frames
              << ",\"trajectory_evaluations_mean\":"
              << double(sum.trajectory_evaluations) / frames
              << ",\"root_iterations_mean\":" << double(sum.root_iterations) / frames;
#endif
    std::cout << ",\"reasons\":{";
    bool first = true;
    for (const auto& [reason, count] : reasons) {
        if (!first)
            std::cout << ',';
        first = false;
        std::cout << '"' << reason << "\":" << count;
    }
    std::cout << "}}\n" << std::flush;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3)
            throw std::invalid_argument("Usage: planner_benchmark CONFIG [FRAMES_PER_SCENARIO]");
        const int frames = argc == 3 ? std::stoi(argv[2]) : 200;
        if (frames < 1 || frames > 100000)
            throw std::invalid_argument("Frames must be between 1 and 100000");
        tools::Logger::instance().init({.level = tools::LogLevel::Off, .enable_console = false});
        const std::array scenarios{
            Scenario{"static4", 4, 3., 0., 0., 0., 0., 0.},
            Scenario{"linear4", 4, 3., 0., .5, -.1, .08, .1},
            Scenario{"rotating4_near", 4, 1., 2., 0., 0., .08, .1},
            Scenario{"rotating4_fast", 4, 3., 7.5, 0., 0., .08, .1},
            Scenario{"rotating4_far", 4, 5., 2., 0., 0., .08, .1},
            Scenario{"static2", 2, 3., 0., 0., 0., 0., 0.},
            Scenario{"linear2", 2, 3., 0., .5, -.1, 0., 0.},
            Scenario{"rotating2", 2, 3., 2., 0., 0., 0., 0.}};
        for (const auto& scenario : scenarios)
            benchmark(argv[1], frames, scenario);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Planner benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
