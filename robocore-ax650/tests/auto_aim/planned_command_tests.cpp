#include "task/planned_command.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace std::chrono_literals;

namespace {
using namespace task::runtime;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct Fixture {
    CommandClock::time_point observed{10s};
    PlannedCommand planned;
    CurrentTarget target;
    io::GimbalSnapshot feedback;

    Fixture() {
        planned.command = {.control = true, .shoot = true, .yaw = 1.2, .yaw_vel = .3,
                           .yaw_acc = .4, .pitch = -.1, .pitch_vel = -.2, .pitch_acc = .6,
                           .valid_until = observed + 100ms};
        planned.session = 3;
        planned.tracking_generation = 7;
        planned.sequence = 2;
        planned.computed_at = observed + 12ms;
        planned.observation_time = observed;
        target = {.present = true, .observed = true, .session = 3,
                  .tracking_generation = 7, .observation_time = observed};
        feedback.mode = io::GimbalMode::AUTO_AIM;
        feedback.session = 3;
        feedback.feedback_fresh = true;
    }

    SelectedCommand select(std::chrono::milliseconds offset) const {
        return select_command(planned, target, feedback, observed + offset);
    }
};

void absolute_expiry_and_repetition() {
    Fixture f;
    const auto original = f.planned.command.valid_until;
    for (const auto time : {12ms, 20ms, 40ms, 80ms, 99ms}) {
        const auto selected = f.select(time);
        require(selected.status == CommandStatus::active && selected.command.control,
                "Fresh completed command could not be reused");
        require(selected.command.yaw == 1.2 && selected.command.pitch == -.1 &&
                    selected.command.yaw_vel == .3 && selected.command.pitch_acc == .6,
                "Sender extrapolated or changed the completed command");
        require(selected.command.valid_until == original,
                "Repeated send renewed original observation expiry");
    }
    f.target.observation_time = f.observed + 90ms;
    const auto expired = f.select(100ms);
    require(expired.status == CommandStatus::expired_plan && !expired.command.control &&
                !expired.command.shoot,
            "Newer tracking observation revived an expired old planning result");
    require(expired.expected_session == f.feedback.session,
            "Fallback hold used an obsolete planning session");
    require(f.planned.command.valid_until == original,
            "Selection mutated the immutable planning result");
}

void generation_and_session_invalidation() {
    Fixture f;
    f.target.present = false;
    require(f.select(20ms).status == CommandStatus::no_target,
            "Lost target kept an active old planning result");
    f.target.present = true;
    ++f.target.tracking_generation;
    require(f.select(20ms).status == CommandStatus::changed_target &&
                !f.select(20ms).command.control,
            "Same-identity reacquisition accepted a pre-loss result");
    f.target.tracking_generation = f.planned.tracking_generation;
    ++f.feedback.session;
    require(f.select(20ms).status == CommandStatus::changed_session,
            "Feedback recovery accepted a previous-session result");
    f.feedback.session = f.planned.session;
    ++f.target.session;
    require(f.select(20ms).status == CommandStatus::changed_session,
            "Mixed tracker/gimbal sessions were accepted");
}

void stopped_and_future_values() {
    Fixture f;
    f.feedback.mode = io::GimbalMode::IDLE;
    require(f.select(20ms).status == CommandStatus::inactive_mode,
            "Inactive mode allowed an old completed command");
    f.feedback.mode = io::GimbalMode::AUTO_AIM;
    f.planned.command.control = false;
    require(f.select(20ms).status == CommandStatus::stopped_plan &&
                !f.select(20ms).command.shoot,
            "Stopped solve retained motion or firing permission");
    f.planned.command.control = true;
    require(f.select(11ms).status == CommandStatus::future_plan,
            "Future completion timestamp was accepted");
    f.planned.computed_at = f.observed + 1ms;
    f.planned.observation_time = f.observed + 50ms;
    require(f.select(20ms).status == CommandStatus::future_plan,
            "Future source observation was accepted");
    f.planned.observation_time = f.observed;
    f.target.observation_time = f.observed + 50ms;
    require(f.select(20ms).status == CommandStatus::future_target,
            "Future current target was accepted");
    f.target.observation_time = f.observed;
    f.planned.command.valid_until.reset();
    require(f.select(20ms).status == CommandStatus::expired_plan,
            "Active planning result without observation deadline was accepted");
    f.planned.sequence = 0;
    require(f.select(20ms).status == CommandStatus::unpublished,
            "Unpublished snapshot was treated as a completed command");
}

void firing_requires_current_observation() {
    Fixture f;
    require(f.select(20ms).command.shoot,
            "Aligned fixture did not exercise stored firing permission");
    f.target.observed = false;
    require(f.select(20ms).command.control && !f.select(20ms).command.shoot,
            "Temporarily unobserved target reused stored firing permission");
    f.target.observed = true;
    f.target.observation_time = f.observed + 10ms;
    require(f.select(20ms).command.control && !f.select(20ms).command.shoot,
            "New measurement not included in solve reused old firing permission");
    f.target.observation_time = f.observed;
    f.feedback.feedback_fresh = false;
    require(f.select(20ms).command.control && !f.select(20ms).command.shoot,
            "Fixed-camera/no-feedback route exposed a firing command");
}
} // namespace

int main() {
    try {
        absolute_expiry_and_repetition();
        generation_and_session_invalidation();
        stopped_and_future_values();
        firing_requires_current_observation();
        std::cout << "PASS completed-command reuse, original expiry, session/track generation "
                     "and current-observation firing guards\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
