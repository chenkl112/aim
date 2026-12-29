#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include "io/command.hpp"

namespace task::runtime {

using CommandClock = std::chrono::steady_clock;

// 规划线程发布的不可变值；valid_until 始终来自原始有效观测，重发不得续期。
struct PlannedCommand {
    io::Command command;
    std::uint64_t session = 0;
    std::uint64_t tracking_generation = 0;
    std::uint64_t sequence = 0;
    CommandClock::time_point computed_at{};
    std::optional<CommandClock::time_point> observation_time;
};

// 发送线程只读取当前轨迹的身份/时效信息，不访问规划器或可变滤波器。
struct CurrentTarget {
    bool present = false;
    bool observed = false;
    std::uint64_t session = 0;
    std::uint64_t tracking_generation = 0;
    std::optional<CommandClock::time_point> observation_time;
};

enum class CommandStatus {
    active,
    unpublished,
    no_target,
    inactive_mode,
    changed_session,
    changed_target,
    stopped_plan,
    future_target,
    future_plan,
    expired_plan,
};

inline const char* command_status_name(CommandStatus status) {
    switch (status) {
    case CommandStatus::active: return "active";
    case CommandStatus::unpublished: return "unpublished";
    case CommandStatus::no_target: return "no_target";
    case CommandStatus::inactive_mode: return "inactive_mode";
    case CommandStatus::changed_session: return "changed_session";
    case CommandStatus::changed_target: return "changed_target";
    case CommandStatus::stopped_plan: return "stopped_plan";
    case CommandStatus::future_target: return "future_target";
    case CommandStatus::future_plan: return "future_plan";
    case CommandStatus::expired_plan: return "expired_plan";
    }
    return "unknown";
}

struct SelectedCommand {
    io::Command command;
    std::uint64_t expected_session = 0;
    CommandStatus status = CommandStatus::unpublished;
};

// 返回停控命令时，Gimbal 沿用本会话最后有效目标；不把旧规划重新标为新鲜目标。
inline SelectedCommand select_command(const PlannedCommand& planned, const CurrentTarget& target,
                                      const io::GimbalSnapshot& feedback,
                                      CommandClock::time_point now) {
    SelectedCommand result;
    result.expected_session = feedback.session;
    if (planned.sequence == 0)
        return result;
    if (feedback.mode != io::GimbalMode::AUTO_AIM) {
        result.status = CommandStatus::inactive_mode;
        return result;
    }
    if (!target.present) {
        result.status = CommandStatus::no_target;
        return result;
    }
    if (target.session != feedback.session || planned.session != feedback.session) {
        result.status = CommandStatus::changed_session;
        return result;
    }
    if (target.tracking_generation != planned.tracking_generation) {
        result.status = CommandStatus::changed_target;
        return result;
    }
    if (!target.observation_time || *target.observation_time > now) {
        result.status = CommandStatus::future_target;
        return result;
    }
    if (!planned.command.control) {
        result.status = CommandStatus::stopped_plan;
        return result;
    }
    if (planned.computed_at > now || !planned.observation_time ||
        *planned.observation_time > now) {
        result.status = CommandStatus::future_plan;
        return result;
    }
    if (!planned.command.valid_until || now >= *planned.command.valid_until) {
        result.status = CommandStatus::expired_plan;
        return result;
    }
    result.command = planned.command;
    result.expected_session = planned.session;
    result.status = CommandStatus::active;
    // 新量测尚未纳入求解或本帧未观测到目标时，不重复沿用旧开火许可。
    result.command.shoot = result.command.shoot && feedback.feedback_fresh && target.observed &&
                           target.observation_time == planned.observation_time;
    return result;
}

} // namespace task::runtime
