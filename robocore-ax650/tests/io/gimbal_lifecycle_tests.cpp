#include "io/gimbal/gimbal.hpp"
#include "test_support.hpp"
#include "tools/crc.hpp"
#include "tools/logger.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

namespace {
using namespace test;

class Config {
  public:
    explicit Config(const std::string& port) {
        auto pattern = (std::filesystem::temp_directory_path() / "robocore-io-XXXXXX").string();
        std::vector<char> name(pattern.begin(), pattern.end());
        name.push_back('\0');
        require(::mkdtemp(name.data()) != nullptr, "Cannot create temporary config directory");
        directory_ = name.data();
        std::ofstream file(path());
        file << "[gimbal]\ncom_port = \"" << port << "\"\nbaudrate = 115200\n";
        require(file.good(), "Cannot write temporary config");
    }
    ~Config() {
        std::error_code ignored;
        std::filesystem::remove_all(directory_, ignored);
    }
    std::string path() const {
        return (directory_ / "test.toml").string();
    }

  private:
    std::filesystem::path directory_;
};

void rm27_protocol() {
    Pty pty;
    // 独立按固件布局生成的线上向量，不使用上位机结构体编码。
    const uint8_t feedback[] = {
        0x01, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa0, 0x3f, 0x00, 0x00, 0x40,
        0xbf, 0x00, 0x00, 0x80, 0x3e, 0x00, 0x00, 0x00, 0xbf, 0xf0, 0xf1};
    const uint8_t expected[] = {
        0x01, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40,
        0x40, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x00, 0xa0, 0x40, 0x00, 0x00, 0xc0,
        0x40, 0x40, 0x01};
    std::jthread sender([&](std::stop_token stop) {
        while (!stop.stop_requested()) {
            pty.send(reinterpret_cast<const uint8_t*>("SP"), 2);
            auto bad = std::vector<uint8_t>(std::begin(feedback), std::end(feedback));
            bad.back() ^= 0x80;
            pty.send(bad.data(), bad.size());
            pty.send(feedback, 7);
            std::this_thread::sleep_for(1ms);
            pty.send(feedback + 7, sizeof(feedback) - 7);
            pty.send(feedback, sizeof(feedback));
            std::this_thread::sleep_for(5ms);
        }
    });
    io::Gimbal device(io::GimbalConfig{.port = pty.name(), .bullet_speed = 22});
    const auto snapshot = device.snapshot();
    require(snapshot.mode == io::GimbalMode::AUTO_AIM && snapshot.feedback_fresh,
            "CRC stream did not recover from noise, corruption, and fragmented frames");
    require(snapshot.state.yaw == 1.25f && snapshot.state.yaw_vel == -0.75f &&
                snapshot.state.pitch == 0.25f && snapshot.state.pitch_vel == -0.5f &&
                snapshot.state.bullet_speed == 22,
            "RM27 feedback units or configured bullet speed are incorrect");
    device.send(io::Command{.control = true, .yaw = 1, .yaw_vel = 2, .yaw_acc = 3,
                            .pitch = 0.125, .pitch_vel = 5, .pitch_acc = 6});
    const auto bytes = pty.receive(27);
    require(std::equal(bytes.begin(), bytes.end(), std::begin(expected)),
            "RM27 output differs from the 27-byte mode + 6 floats + CRC16 protocol");
    sender.request_stop();
    sender.join();
}

void silent_start() {
    Pty pty; // 对端保持打开，但不发送任何字节。
    Config config(pty.name());
    const auto start = Clock::now();
    bool timed_out = false;
    try {
        io::Gimbal device(config.path());
    } catch (const std::runtime_error& error) {
        timed_out =
            std::string(error.what()).find("first valid gimbal packet") != std::string::npos;
    }
    const auto elapsed = Clock::now() - start;
    require(timed_out, "Silent device did not report the first-packet timeout");
    require(elapsed >= 2900ms && elapsed < 4500ms, "Timeout cleanup blocked beyond its deadline");
    std::cout << "first-packet timeout including cleanup: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms\n";
}

void idle_shutdown() {
    Pty pty;
    Config config(pty.name());
    io::GimbalToVision packet{};
    packet.q[0] = 1.0f;
    packet.crc16 = tools::get_crc16(reinterpret_cast<const uint8_t*>(&packet), sizeof(packet) - 2);
    std::atomic<bool> peer_failed{false};
    std::jthread peer([&](std::stop_token stop) {
        while (!stop.stop_requested()) {
            const auto count = ::write(pty.master(), &packet, sizeof(packet));
            if (count < 0 && errno != EAGAIN && errno != EINTR && errno != EIO) {
                peer_failed = true;
                break;
            }
            std::this_thread::sleep_for(10ms);
        }
    });
    auto device = std::make_unique<io::Gimbal>(config.path());
    peer.request_stop();
    peer.join();
    require(!peer_failed, "PTY peer failed during idle startup");
    require(device->mode() == io::GimbalMode::IDLE, "Expected an idle feedback fixture");
    std::this_thread::sleep_for(100ms); // 让接收线程进入无数据的等待状态。
    const auto start = Clock::now();
    device.reset();
    const auto elapsed = Clock::now() - start;
    require(elapsed < 1s, "Idle device destructor did not join the receiver promptly");
    std::cout << "idle shutdown: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms\n";
}
class FeedbackPeer {
  public:
    Pty pty;
    std::atomic<bool> active{true};
    std::atomic<uint8_t> mode{1};
    std::atomic<float> yaw{0};
    std::atomic<float> pitch{0};
    std::jthread sender;
    std::unique_ptr<io::Gimbal> device;

    explicit FeedbackPeer(bool prepend_false_header = false,
                          std::chrono::milliseconds reconnect_delay = 250ms,
                          std::chrono::milliseconds feedback_timeout = 100ms)
        : sender([&, prepend_false_header](std::stop_token stop) {
              while (!stop.stop_requested()) {
                  if (active) {
                      io::GimbalToVision packet{};
                      packet.mode = mode;
                      packet.yaw = yaw;
                      packet.pitch = pitch;
                      packet.q[0] = 1;
                      packet.crc16 = tools::get_crc16(reinterpret_cast<const uint8_t*>(&packet),
                                                      sizeof(packet) - 2);
                      if (prepend_false_header) {
                          const auto count = ::write(pty.master(), "SP", 2);
                          if (count != 2)
                              return;
                      }
                      const auto count = ::write(pty.master(), &packet, sizeof(packet));
                      if (count < 0 && errno != EAGAIN && errno != EINTR)
                          return;
                  }
                  std::this_thread::sleep_for(5ms);
              }
          }) {
        device = std::make_unique<io::Gimbal>(io::GimbalConfig{.port = pty.name(),
                                                               .feedback_timeout = feedback_timeout,
                                                               .reconnect_delay = reconnect_delay});
        std::this_thread::sleep_for(40ms);
    }
    ~FeedbackPeer() {
        sender.request_stop();
        if (sender.joinable())
            sender.join();
        device.reset();
    }
    io::VisionToGimbal command(float yaw = 0, std::optional<uint64_t> session = std::nullopt,
                               float pitch = 0) {
        return command(io::Command{.control = true, .shoot = true, .yaw = yaw, .pitch = pitch},
                       session);
    }
    io::VisionToGimbal command(const io::Command& command,
                               std::optional<uint64_t> session = std::nullopt) {
        device->send(command, session);
        io::VisionToGimbal result{};
        auto* bytes = reinterpret_cast<uint8_t*>(&result);
        size_t count = 0;
        const auto deadline = Clock::now() + 1s;
        while (count < sizeof(result) && Clock::now() < deadline) {
            const auto n = ::read(pty.master(), bytes + count, sizeof(result) - count);
            if (n > 0)
                count += static_cast<size_t>(n);
            else
                std::this_thread::sleep_for(1ms);
        }
        require(count == sizeof(result), "Missing outgoing gimbal command");
        require(result.mode <= 2, "Invalid outgoing RM27 mode");
        require(tools::check_crc16(bytes, sizeof(result)), "Invalid outgoing RM27 CRC16");
        return result;
    }
};

void absolute_targets() {
    FeedbackPeer peer;
    peer.yaw = 1.25f;
    peer.pitch = 0.125f;
    const auto deadline = Clock::now() + 200ms;
    while ((peer.device->state().yaw != 1.25f || peer.device->state().pitch != 0.125f) &&
           Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    require(peer.device->state().yaw == 1.25f && peer.device->state().pitch == 0.125f,
            "Nonzero feedback fixture was not received");
    for (const float delta : {0.02f, 0.08f, -0.04f, -0.12f}) {
        const float target_yaw = 1.25f + delta;
        const float target_pitch = 0.125f + delta;
        const auto packet = peer.command(target_yaw, std::nullopt, target_pitch);
        require(packet.yaw == target_yaw && packet.pitch == target_pitch,
                "Absolute target lost feedback offset, double-added feedback, or saturated to a fixed step");
        require(packet.yaw_vel == 0 && packet.yaw_acc == 0 && packet.pitch_vel == 0 &&
                    packet.pitch_acc == 0,
                "Zero command feedforward was not preserved");
    }
    const auto feedforward =
        peer.command(io::Command{.control = true, .shoot = false, .yaw = 1.25f + 0.02f,
                                 .yaw_vel = -1.5, .yaw_acc = 2.25, .pitch = 0.125f - 0.02f,
                                 .pitch_vel = 3.5, .pitch_acc = -4.25});
    require(feedforward.yaw == 1.25f + 0.02f && feedforward.pitch == 0.125f - 0.02f &&
                feedforward.yaw_vel == -1.5f && feedforward.yaw_acc == 2.25f &&
                feedforward.pitch_vel == 3.5f && feedforward.pitch_acc == -4.25f,
            "Velocity or acceleration feedforward was not transmitted");
    require(peer.command(1.25f, std::nullopt, -1).pitch == -0.3f &&
                peer.command(1.25f, std::nullopt, 1).pitch == 0.43888f,
            "Pitch limits do not match RM27 firmware radians");

    const float pi = std::acos(-1.0f);
    peer.yaw = pi - 0.01f;
    const auto wrap_deadline = Clock::now() + 200ms;
    while (peer.device->state().yaw != pi - 0.01f && Clock::now() < wrap_deadline)
        std::this_thread::sleep_for(1ms);
    require(peer.device->state().yaw == pi - 0.01f, "Wrapped feedback fixture was not received");
    const auto wrapped = peer.command(-pi + 0.01f, std::nullopt, 0.125f);
    require(std::abs(wrapped.yaw - (pi + 0.01f)) < 1e-6f && wrapped.mode == 2,
            "Yaw crossing +/-pi did not preserve the nearest equivalent absolute target");
}

void hold_feedback() {
    FeedbackPeer peer;
    peer.yaw = 0.8f;
    peer.pitch = -0.12f;
    const auto deadline = Clock::now() + 200ms;
    while ((peer.device->state().yaw != 0.8f || peer.device->state().pitch != -0.12f) &&
           Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    require(peer.device->state().yaw == 0.8f && peer.device->state().pitch == -0.12f,
            "Hold feedback fixture was not received");
    const auto held = [&](const io::Command& command, uint8_t mode,
                          std::optional<uint64_t> session = std::nullopt) {
        const auto packet = peer.command(command, session);
        require(packet.mode == mode && packet.yaw == 0.8f && packet.pitch == -0.12f &&
                    packet.yaw_vel == 0 && packet.yaw_acc == 0 && packet.pitch_vel == 0 &&
                    packet.pitch_acc == 0,
                "Rejected command failed to hold nonzero feedback with firing disabled");
    };
    held(io::Command{}, 1);
    held(io::Command{.control = false, .yaw_vel = 1, .yaw_acc = 2, .pitch_vel = 3,
                     .pitch_acc = 4},
         1);
    held(io::Command{.control = true, .shoot = true, .yaw = 2, .pitch = 0.2,
                     .valid_until = Clock::now() - 1ms}, 1);
    held(io::Command{.control = true, .shoot = true,
                     .yaw = std::numeric_limits<double>::quiet_NaN()}, 1);
    held(io::Command{.control = true, .shoot = true, .yaw = 2}, 1,
         peer.device->session() + 1);
    peer.active = false;
    std::this_thread::sleep_for(160ms);
    held(io::Command{.control = true, .shoot = true, .yaw = 2}, 0);
}

// 从另一个从端描述符填满同一 PTY 的发送缓冲区，保留主端到从端的反馈通路。
// 填充 0xff；测试从首个非填充字节读取完整的 27 字节控制帧。
void fill_output(const Pty& pty) {
    const int fd = ::open(pty.name().c_str(), O_WRONLY | O_NONBLOCK | O_NOCTTY);
    require(fd >= 0, "Cannot open PTY output filler");
    const std::vector<uint8_t> filler(4096, 0xff);
    auto last_write = Clock::now();
    const auto deadline = last_write + 1s;
    size_t filled = 0;
    while (Clock::now() < deadline && Clock::now() - last_write < 15ms) {
        const auto count = ::write(fd, filler.data(), filler.size());
        if (count > 0) {
            filled += static_cast<size_t>(count);
            last_write = Clock::now();
        } else if (count < 0 && (errno == EAGAIN || errno == EINTR)) {
            std::this_thread::sleep_for(1ms);
        } else {
            ::close(fd);
            throw std::runtime_error("Cannot fill PTY output");
        }
    }
    ::close(fd);
    require(filled > 0 && Clock::now() < deadline, "PTY output did not reach stable backpressure");
}

io::VisionToGimbal drain_command(const Pty& pty) {
    std::vector<uint8_t> command;
    const auto deadline = Clock::now() + 1s;
    while (Clock::now() < deadline) {
        uint8_t bytes[4096];
        const auto count = ::read(pty.master(), bytes, sizeof(bytes));
        if (count > 0) {
            for (ssize_t i = 0; i < count; ++i) {
                if (command.empty() && bytes[i] == 0xff)
                    continue;
                command.push_back(bytes[i]);
                if (command.size() == sizeof(io::VisionToGimbal)) {
                    io::VisionToGimbal packet{};
                    std::memcpy(&packet, command.data(), sizeof(packet));
                    return packet;
                }
            }
        } else {
            std::this_thread::sleep_for(1ms);
        }
    }
    throw std::runtime_error("Missing command after draining PTY backpressure");
}

void feedback_pose(FeedbackPeer& peer, float yaw, float pitch) {
    peer.yaw = yaw;
    peer.pitch = pitch;
    const auto deadline = Clock::now() + 300ms;
    while ((peer.device->state().yaw != yaw || peer.device->state().pitch != pitch) &&
           Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    require(peer.device->state().yaw == yaw && peer.device->state().pitch == pitch,
            "Updated feedback pose did not reach the gimbal");
}

void held_target(const io::VisionToGimbal& packet, float yaw, float pitch) {
    require(packet.mode == 1 && packet.yaw == yaw && packet.pitch == pitch,
            "Target loss did not preserve the last transmitted target angles");
    require(packet.yaw_vel == 0 && packet.yaw_acc == 0 && packet.pitch_vel == 0 &&
                packet.pitch_acc == 0,
            "Target hold retained motion feedforward");
}

void hold_last_target() {
    FeedbackPeer peer;
    feedback_pose(peer, 0.4f, 0.1f);
    // 启动时只有反馈，不把首次保持包错误地提升成一个目标。
    held_target(peer.command(io::Command{}), 0.4f, 0.1f);
    feedback_pose(peer, 0.5f, 0.2f);
    held_target(peer.command(io::Command{}), 0.5f, 0.2f);

    io::Command command{.control = true, .shoot = true, .yaw = 0.5, .yaw_vel = 2,
                        .yaw_acc = 3, .pitch = 0.2, .pitch_vel = 4, .pitch_acc = 5};
    const auto accepted = peer.command(command);
    require(accepted.mode == 2, "Aligned valid target did not exercise a firing-capable packet");
    feedback_pose(peer, 0.8f, -0.1f);
    held_target(peer.command(io::Command{.shoot = true}), accepted.yaw, accepted.pitch);
    feedback_pose(peer, 1.1f, 0.3f);
    held_target(peer.command(io::Command{}), accepted.yaw, accepted.pitch);

    command.yaw = 2;
    command.pitch = 0.3;
    command.valid_until = Clock::now() - 1ms;
    held_target(peer.command(command), accepted.yaw, accepted.pitch);
    command.valid_until.reset();
    held_target(peer.command(command, peer.device->session() + 1), accepted.yaw, accepted.pitch);
    command.yaw = std::numeric_limits<double>::quiet_NaN();
    held_target(peer.command(command), accepted.yaw, accepted.pitch);
    command.yaw = std::numeric_limits<double>::max();
    held_target(peer.command(command), accepted.yaw, accepted.pitch);

    // 缓存的是实际线上最近等价 yaw 和限位后的 pitch，而非未经转换的输入值。
    command.yaw = 1.1 + 2 * std::acos(-1.0);
    command.pitch = 1;
    command.shoot = false;
    const auto replaced = peer.command(command);
    require(std::abs(replaced.yaw - 1.1f) < 1e-6f && replaced.pitch == 0.43888f,
            "Fixture did not exercise yaw wrapping and pitch limits");
    feedback_pose(peer, -0.4f, -0.2f);
    held_target(peer.command(io::Command{}), replaced.yaw, replaced.pitch);
}

void hold_last_session() {
    FeedbackPeer peer;
    const auto first_session = peer.device->session();
    const auto old = peer.command(io::Command{.control = true, .yaw = 0.7, .pitch = 0.15});
    held_target(peer.command(io::Command{}), old.yaw, old.pitch);
    peer.mode = 0;
    auto deadline = Clock::now() + 300ms;
    while (peer.device->mode() != io::GimbalMode::IDLE && Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    require(peer.device->mode() == io::GimbalMode::IDLE, "Mode transition was not received");
    feedback_pose(peer, -0.6f, -0.1f);
    const auto idle = peer.command(io::Command{});
    require(idle.mode == 0 && idle.yaw == -0.6f && idle.pitch == -0.1f,
            "IDLE retained a previous target instead of its feedback hold");
    peer.mode = 1;
    deadline = Clock::now() + 300ms;
    while (peer.device->mode() != io::GimbalMode::AUTO_AIM && Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    require(peer.device->session() != first_session, "Mode cycle did not change session");
    held_target(peer.command(io::Command{}), -0.6f, -0.1f);
    held_target(peer.command(io::Command{.control = true, .yaw = 2}, first_session), -0.6f, -0.1f);
    feedback_pose(peer, -0.8f, 0.12f);
    held_target(peer.command(io::Command{}), -0.8f, 0.12f);

    const auto next = peer.command(io::Command{.control = true, .yaw = 1.4, .pitch = 0.2});
    held_target(peer.command(io::Command{}), next.yaw, next.pitch);
    const auto before_timeout = peer.device->session();
    peer.active = false;
    std::this_thread::sleep_for(160ms);
    require(!peer.device->snapshot().feedback_fresh, "Feedback did not expire");
    const auto expired = peer.command(io::Command{});
    require(expired.mode == 0 && expired.yaw == -0.8f && expired.pitch == 0.12f,
            "Silent feedback kept an active target hold");
    peer.yaw = 0.2f;
    peer.pitch = -0.2f;
    peer.active = true;
    deadline = Clock::now() + 300ms;
    while ((peer.device->session() == before_timeout || !peer.device->snapshot().feedback_fresh) &&
           Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    require(peer.device->session() != before_timeout, "Feedback recovery reused the old session");
    held_target(peer.command(io::Command{}), 0.2f, -0.2f);
}

// 保留读取块中余下的帧，避免并发发送时一次 read 返回两包而测试丢弃第二包。
std::vector<io::VisionToGimbal> drain_packets(const Pty& pty, size_t wanted) {
    std::vector<uint8_t> bytes;
    std::vector<io::VisionToGimbal> packets;
    const auto deadline = Clock::now() + 1s;
    while (Clock::now() < deadline && packets.size() < wanted) {
        uint8_t chunk[4096];
        const auto count = ::read(pty.master(), chunk, sizeof(chunk));
        if (count <= 0) {
            std::this_thread::sleep_for(1ms);
            continue;
        }
        for (ssize_t i = 0; i < count; ++i) {
            if (bytes.empty() && packets.empty() && chunk[i] == 0xff)
                continue;
            bytes.push_back(chunk[i]);
            if (bytes.size() == sizeof(io::VisionToGimbal)) {
                io::VisionToGimbal packet{};
                std::memcpy(&packet, bytes.data(), sizeof(packet));
                require(tools::check_crc16(bytes.data(), bytes.size()),
                        "Invalid CRC after draining queued target packets");
                packets.push_back(packet);
                bytes.clear();
            }
        }
    }
    require(packets.size() == wanted, "Missing packet while draining queued targets");
    return packets;
}

// 4096 字节写返回 EAGAIN 时，PTY 仍可能容纳不足一块的小包。
// 单字节补满并等待稳定，确保后续 27 字节帧确实遇到背压。
void fill_small_output(const Pty& pty) {
    const int fd = ::open(pty.name().c_str(), O_WRONLY | O_NONBLOCK | O_NOCTTY);
    require(fd >= 0, "Cannot open small-write PTY filler");
    const uint8_t filler = 0xff;
    auto last_write = Clock::now();
    const auto deadline = last_write + 1s;
    while (Clock::now() < deadline && Clock::now() - last_write < 30ms) {
        const auto count = ::write(fd, &filler, 1);
        if (count == 1) {
            last_write = Clock::now();
        } else if (count < 0 && (errno == EAGAIN || errno == EINTR)) {
            std::this_thread::sleep_for(1ms);
        } else {
            ::close(fd);
            throw std::runtime_error("Cannot fill remaining PTY output space");
        }
    }
    ::close(fd);
    require(Clock::now() < deadline, "Small-write PTY saturation did not stabilize");
}

void hold_last_backpressure() {
    FeedbackPeer peer;
    const auto previous = peer.command(io::Command{.control = true, .yaw = 0.6, .pitch = 0.2});
    fill_output(peer.pty);
    fill_small_output(peer.pty);
    std::atomic<bool> first_finished{false};
    std::atomic<bool> second_started{false};
    std::atomic<bool> second_finished{false};
    const auto session = peer.device->session();
    // 首包为不会过期的保持包。即使它部分写入，也不会因目标到期而合法撤销。
    std::jthread first([&] {
        peer.device->send(io::Command{}, session);
        first_finished = true;
    });
    std::this_thread::sleep_for(20ms);
    require(!first_finished, "Non-expiring hold did not encounter small-write backpressure");
    // 让目标在发送队列中到期，而非在一个已经开始写出的前缀后到期。
    // 后者允许生产代码撤销残帧并关闭会话，不能据此断言线程必须保持阻塞。
    std::jthread second([&] {
        io::Command target{.control = true, .shoot = true, .yaw = 1.4, .pitch = -0.1,
                           .valid_until = Clock::now() + 60ms};
        second_started = true;
        peer.device->send(target, session);
        second_finished = true;
    });
    while (!second_started)
        std::this_thread::sleep_for(1ms);
    std::this_thread::sleep_for(90ms);
    require(!first_finished && !second_finished,
            "Queued target fixture escaped before draining the non-expiring hold");
    feedback_pose(peer, -0.2f, -0.2f);
    const auto packets = drain_packets(peer.pty, 2);
    first.join();
    second.join();
    held_target(packets[0], previous.yaw, previous.pitch);
    held_target(packets[1], previous.yaw, previous.pitch);
    feedback_pose(peer, 0.3f, 0.1f);
    held_target(peer.command(io::Command{}), previous.yaw, previous.pitch);
}

void hold_last_concurrent() {
    FeedbackPeer peer;
    fill_output(peer.pty);
    std::atomic<bool> first_started{false};
    std::jthread first([&] {
        first_started = true;
        peer.device->send(io::Command{.control = true, .yaw = 0.7, .pitch = 0.12});
    });
    while (!first_started)
        std::this_thread::sleep_for(1ms);
    std::this_thread::sleep_for(25ms);
    std::jthread second([&] {
        peer.device->send(io::Command{.control = true, .yaw = 1.1, .pitch = 0.21});
    });
    std::this_thread::sleep_for(20ms);
    const auto packets = drain_packets(peer.pty, 2);
    first.join();
    second.join();
    require((packets[0].yaw == 0.7f && packets[1].yaw == 1.1f) ||
                (packets[0].yaw == 1.1f && packets[1].yaw == 0.7f),
            "Concurrent target transmissions lost or duplicated a target");
    feedback_pose(peer, -0.3f, -0.15f);
    held_target(peer.command(io::Command{}), packets.back().yaw, packets.back().pitch);
}

void backpressure(const std::string& scenario) {
    FeedbackPeer peer;
    fill_output(peer.pty);
    const auto initial = peer.device->snapshot();
    std::atomic<bool> finished{false};
    std::jthread writer([&] {
        const auto expected_session = scenario == "backpressure_mode"
                                          ? std::nullopt
                                          : std::optional<uint64_t>{initial.session};
        io::Command command{.control = true, .shoot = true};
        if (scenario == "backpressure_deadline")
            command.valid_until = Clock::now() + 70ms;
        peer.device->send(command, expected_session);
        finished = true;
    });
    std::this_thread::sleep_for(25ms);
    require(!finished, "The command did not encounter real PTY backpressure");
    const auto query_started = Clock::now();
    const auto during = peer.device->snapshot();
    require(Clock::now() - query_started < 50ms, "Backpressure blocked the gimbal state lock");
    require(during.feedback_fresh && during.state.received_at > initial.state.received_at,
            "Backpressure prevented feedback from being received");

    if (scenario == "backpressure_mode") {
        peer.mode = 0;
        const auto deadline = Clock::now() + 70ms;
        while (peer.device->snapshot().mode != io::GimbalMode::IDLE && Clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        require(peer.device->snapshot().mode == io::GimbalMode::IDLE,
                "Mode change was blocked by output backpressure");
        peer.mode = 1;
        const auto resume_deadline = Clock::now() + 70ms;
        while (peer.device->snapshot().mode != io::GimbalMode::AUTO_AIM &&
               Clock::now() < resume_deadline) {
            std::this_thread::sleep_for(1ms);
        }
        const auto resumed = peer.device->snapshot();
        require(resumed.mode == io::GimbalMode::AUTO_AIM && resumed.session != initial.session,
                "Mode cycle did not advance the session while the writer was waiting");
    } else if (scenario == "backpressure_timeout") {
        peer.active = false;
        std::this_thread::sleep_for(130ms);
        require(!peer.device->snapshot().feedback_fresh, "Silent feedback did not expire");
    } else if (scenario == "backpressure_deadline") {
        std::this_thread::sleep_for(80ms);
        require(peer.device->snapshot().feedback_fresh,
                "Command deadline fixture lost feedback freshness");
    } else {
        peer.yaw = 0.1f;
        const auto deadline = Clock::now() + 70ms;
        while (peer.device->snapshot().state.yaw != 0.1f && Clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        require(peer.device->snapshot().state.yaw == 0.1f, "Latest alignment feedback was lost");
    }

    require(!finished, "The blocked writer timed out before its safety state could be checked");
    const auto packet = drain_command(peer.pty);
    writer.join();
    const uint8_t expected_mode = scenario == "backpressure_timeout" ? 0 : 1;
    require(packet.mode == expected_mode,
            "A queued command retained stale mode, session, freshness, or firing permission");
    std::cout << "snapshot under backpressure: "
              << std::chrono::duration<double, std::milli>(during.state.received_at -
                                                           initial.state.received_at)
                     .count()
              << " ms of new feedback\n";
}

void reconnect() {
    Pty first;
    const auto link = std::filesystem::temp_directory_path() /
                      ("robocore-gimbal-link-" + std::to_string(::getpid()));
    std::error_code ignored;
    std::filesystem::remove(link, ignored);
    require(::symlink(first.name().c_str(), link.c_str()) == 0, "Cannot create reconnect symlink");
    Config config(link.string());
    std::atomic<bool> first_running{true};
    std::jthread first_sender([&](std::stop_token stop) {
        while (!stop.stop_requested() && first_running) {
            io::GimbalToVision packet{};
            packet.mode = 1;
            packet.q[0] = 1;
            packet.crc16 =
                tools::get_crc16(reinterpret_cast<const uint8_t*>(&packet), sizeof(packet) - 2);
            const auto count = ::write(first.master(), &packet, sizeof(packet));
            if (count < 0 && errno != EAGAIN && errno != EINTR)
                break;
            std::this_thread::sleep_for(5ms);
        }
    });
    auto device = std::make_unique<io::Gimbal>(config.path());
    std::this_thread::sleep_for(40ms);
    const auto old_session = device->session();
    first_running = false;
    first_sender.request_stop();
    first_sender.join();
    first.disconnect();
    const auto idle_deadline = Clock::now() + 500ms;
    while (Clock::now() < idle_deadline && device->mode() != io::GimbalMode::IDLE) {
        std::this_thread::sleep_for(10ms);
    }
    require(device->mode() == io::GimbalMode::IDLE, "Disconnected gimbal stayed active");

    Pty second;
    std::filesystem::remove(link, ignored);
    require(::symlink(second.name().c_str(), link.c_str()) == 0,
            "Cannot replace reconnect symlink");
    std::atomic<bool> second_running{true};
    std::jthread second_sender([&](std::stop_token stop) {
        while (!stop.stop_requested() && second_running) {
            io::GimbalToVision packet{};
            packet.mode = 1;
            packet.q[0] = 1;
            packet.crc16 =
                tools::get_crc16(reinterpret_cast<const uint8_t*>(&packet), sizeof(packet) - 2);
            const auto count = ::write(second.master(), &packet, sizeof(packet));
            if (count < 0 && errno != EAGAIN && errno != EINTR)
                break;
            std::this_thread::sleep_for(5ms);
        }
    });
    const auto deadline = Clock::now() + 2s;
    while (Clock::now() < deadline && device->mode() != io::GimbalMode::AUTO_AIM) {
        std::this_thread::sleep_for(10ms);
    }
    require(device->mode() == io::GimbalMode::AUTO_AIM,
            "Gimbal did not reconnect to the replacement port");
    require(device->session() != old_session, "Reconnect reused the old tracking session");
    second_running = false;
    second_sender.request_stop();
    second_sender.join();
    device.reset();
    std::filesystem::remove(link, ignored);
}

void feedback_timeout() {
    FeedbackPeer peer;
    require(peer.command().mode == 2, "Fresh AUTO_AIM fixture cannot fire");
    peer.active = false;
    std::this_thread::sleep_for(160ms);
    require(peer.device->mode() == io::GimbalMode::IDLE, "Silent feedback remains AUTO_AIM");
    const auto packet = peer.command();
    require(packet.mode == 0 && packet.yaw == 0, "Feedback outage did not disable output");
    const auto old_session = peer.device->session();
    peer.active = true;
    std::this_thread::sleep_for(30ms);
    require(peer.device->session() != old_session, "Feedback recovery reused the old session");
    const auto rejected = peer.command(1, old_session);
    require(rejected.mode == 1 && rejected.yaw == 0, "Old plan survived feedback recovery");
}

void reconnect_shutdown() {
    FeedbackPeer peer(false, 5s);
    peer.sender.request_stop();
    peer.sender.join();
    peer.pty.disconnect();
    const auto deadline = Clock::now() + 500ms;
    while (peer.device->mode() != io::GimbalMode::IDLE && Clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    require(peer.device->mode() == io::GimbalMode::IDLE, "PTY disconnect was not observed");
    const auto start = Clock::now();
    peer.device.reset();
    require(Clock::now() - start < 500ms, "Shutdown waited for the configured reconnect delay");
}

void pose_history() {
    FeedbackPeer peer;
    const auto query = Clock::now() - 20ms;
    const auto first = peer.device->q(query);
    const auto repeated = peer.device->q(query);
    require(first.angularDistance(repeated) < 1e-12, "Repeated query consumed the pose bracket");
    peer.active = false;
    const auto start = Clock::now();
    bool threw = false;
    try {
        peer.device->q(Clock::now() + 200ms);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw && Clock::now() - start < 500ms, "Missing future IMU pose blocked indefinitely");
}

void pose_cancel() {
    // 长反馈超时不能拖住运行时退出；持续反馈也不会满足远期位姿查询。
    FeedbackPeer peer(false, 250ms, 5s);
    const auto query = Clock::now() + 10s;
    std::promise<bool> result;
    auto completed = result.get_future();
    std::jthread waiter([&](std::stop_token stop) {
        try {
            peer.device->q(query, stop);
            result.set_value(false);
        } catch (const std::runtime_error&) {
            result.set_value(true);
        }
    });
    require(completed.wait_for(20ms) == std::future_status::timeout,
            "Future pose query did not wait for its missing sample");
    waiter.request_stop();
    require(completed.wait_for(500ms) == std::future_status::ready && completed.get(),
            "Canceled pose query waited for the full feedback timeout");
    waiter.join();
}

void config_duration_bounds() {
    const auto maximum = std::chrono::milliseconds(std::numeric_limits<std::int32_t>::max());
    io::GimbalConfig config;
    config.feedback_timeout = config.reconnect_delay = maximum;
    io::validate(config);
    const auto rejected = [](const io::GimbalConfig& invalid, const char* field) {
        try {
            io::validate(invalid);
        } catch (const std::runtime_error& error) {
            return std::string(error.what()).find(field) != std::string::npos;
        }
        return false;
    };
    config.feedback_timeout = maximum + 1ms;
    require(rejected(config, "gimbal.feedback_timeout_ms"),
            "Typed feedback timeout accepted overflow");
    config.feedback_timeout = maximum;
    config.reconnect_delay = maximum + 1ms;
    require(rejected(config, "gimbal.reconnect_delay_ms"),
            "Typed reconnect delay accepted overflow");
    config.reconnect_delay = std::chrono::milliseconds::max();
    require(rejected(config, "gimbal.reconnect_delay_ms"),
            "Typed reconnect delay accepted maximum duration");
}

void feedback_alignment() {
    FeedbackPeer peer(true); // 每个无帧头反馈包前先发送 SP 噪声。
    require(peer.command(0.1f).mode == 1, "Yaw misalignment reached the wire as fire");
    require(peer.command(0, std::nullopt, 0.1f).mode == 1,
            "Pitch misalignment reached the wire as fire");
    require(peer.command().mode == 2,
            "Aligned feedback could not fire after CRC resynchronization");
    require(peer.command(2 * std::acos(-1.0)).mode == 2, "Wrapped aligned yaw could not fire");
    const io::Command rounded_outside{
        .control = true, .shoot = true, .yaw = std::nextafter(0.05, 0.0)};
    require(peer.command(rounded_outside).mode == 1,
            "Alignment checked a double value that narrows outside the wire firing threshold");
}

void mode_session() {
    FeedbackPeer peer;
    const auto original = peer.device->session();
    peer.mode = 0;
    std::this_thread::sleep_for(20ms);
    require(peer.command().mode == 0, "IDLE accepted a control/fire command");
    peer.mode = 1;
    std::this_thread::sleep_for(20ms);
    require(peer.device->session() != original, "Mode cycle reused the old tracking session");
    const auto rejected = peer.command(1, original);
    require(rejected.mode == 1 && rejected.yaw == 0,
            "Old plan survived an IDLE/AUTO_AIM mode cycle");
    require(peer.command(0, peer.device->session()).mode == 2,
            "New tracking session cannot control");
    const auto nan = peer.command(std::numeric_limits<float>::quiet_NaN());
    require(nan.mode == 1 && nan.yaw == 0, "NaN control reached the wire");
    const io::Command huge{
        .control = true, .shoot = true, .yaw = std::numeric_limits<double>::max()};
    const auto overflow = peer.command(huge);
    require(overflow.mode == 1 && overflow.yaw == 0, "Float narrowing overflow reached the wire");
}
} // namespace

int main(int argc, char** argv) {
    tools::Logger::instance().init({.level = tools::LogLevel::Off, .enable_console = false});
    try {
        require(argc == 2, "Expected a lifecycle scenario");
        const std::string scenario(argv[1]);
        if (scenario == "rm27_protocol") {
            rm27_protocol();
            absolute_targets();
            hold_feedback();
        } else if (scenario == "silent_start")
            silent_start();
        else if (scenario == "idle_shutdown")
            idle_shutdown();
        else if (scenario == "hold_last_target")
            hold_last_target();
        else if (scenario == "hold_last_session")
            hold_last_session();
        else if (scenario == "hold_last_backpressure")
            hold_last_backpressure();
        else if (scenario == "hold_last_concurrent")
            hold_last_concurrent();
        else if (scenario == "feedback_timeout")
            feedback_timeout();
        else if (scenario == "pose_history")
            pose_history();
        else if (scenario == "pose_cancel")
            pose_cancel();
        else if (scenario == "config_duration_bounds")
            config_duration_bounds();
        else if (scenario == "feedback_alignment")
            feedback_alignment();
        else if (scenario == "reconnect")
            reconnect();
        else if (scenario == "reconnect_shutdown")
            reconnect_shutdown();
        else if (scenario == "mode_session")
            mode_session();
        else if (scenario == "backpressure_mode" || scenario == "backpressure_timeout" ||
                 scenario == "backpressure_deadline" || scenario == "backpressure_alignment")
            backpressure(scenario);
        else
            throw std::runtime_error("Unknown scenario: " + scenario);
        std::cout << "PASS " << scenario << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
