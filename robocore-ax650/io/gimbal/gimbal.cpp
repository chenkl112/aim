#include "gimbal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "tools/crc.hpp"
#include "tools/logger.hpp"
#include "tools/tomlpp.hpp"

namespace io {

static constexpr const char* MODULE = "GIMBAL";

namespace {
GimbalConfig read_legacy_config(const std::string& config_path) {
    const auto config = toml::parse_file(config_path);
    GimbalConfig result;
    result.port = std::string{config["gimbal"]["com_port"].value_or("/dev/ttyUSB0")};
    result.baudrate = config["gimbal"]["baudrate"].value_or(1000000);
    result.feedback_timeout =
        std::chrono::milliseconds(config["gimbal"]["feedback_timeout_ms"].value_or(100));
    result.reconnect_delay =
        std::chrono::milliseconds(config["gimbal"]["reconnect_delay_ms"].value_or(250));
    result.fire_threshold = config["planner"]["fire_thresh"].value_or(0.05);
    result.bullet_speed = config["gimbal"]["bullet_speed"].value_or(0.0);
    return result;
}
} // namespace

Gimbal::Gimbal(const std::string& config_path) : Gimbal(read_legacy_config(config_path)) {}

Gimbal::Gimbal(const GimbalConfig& config)
    : com_port_(config.port), baudrate_(config.baudrate), fire_thresh_(config.fire_threshold),
      feedback_timeout_(config.feedback_timeout), reconnect_delay_(config.reconnect_delay) {
    validate(config);
    state_.bullet_speed = static_cast<float>(config.bullet_speed);
    if (const char* trace_path = std::getenv("AX650_TRACE");
        trace_path && *trace_path) {
        trace_.open(trace_path, std::ios::out | std::ios::trunc);
        if (trace_) {
            trace_started_ = std::chrono::steady_clock::now();
            trace_ << "type,time_ms,mode,yaw,yaw_vel,yaw_acc,pitch,pitch_vel,pitch_acc,crc,feedback_yaw,feedback_pitch\n";
            trace_.flush();
        }
    }

    if (!serial_.open(com_port_, baudrate_)) {
        LOG_ERROR(MODULE, "[Gimbal] Failed to open serial: {}", com_port_);
        throw std::runtime_error("failed to open gimbal serial: " + com_port_);
    }

    thread_ = std::thread(&Gimbal::read_thread, this);

    std::unique_lock<std::mutex> lock(mutex_);
    if (!first_packet_cv_.wait_for(lock, std::chrono::seconds(3),
                                   [this] { return first_packet_received_; })) {
        const char* vision_always = std::getenv("AX650_VISION_ALWAYS");
        if (!vision_always || std::string(vision_always) != "1") {
            lock.unlock();
            request_stop();
            if (thread_.joinable())
                thread_.join();
            LOG_ERROR(MODULE, "[Gimbal] Timed out waiting for the first valid packet");
            throw std::runtime_error("timed out waiting for the first valid gimbal packet");
        }
        LOG_WARN(MODULE, "[Gimbal] Vision benchmark mode: continuing without feedback");
    } else {
        LOG_INFO(MODULE, "[Gimbal] First q received.");
    }
}

Gimbal::~Gimbal() {
    send(false, false, 0, 0, 0, 0, 0, 0);
    request_stop();
    if (thread_.joinable())
        thread_.join();
}

void Gimbal::request_stop() {
    {
        // 与条件变量的谓词共用同一把锁，避免谓词检查和进入等待之间漏掉退出通知。
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    serial_.close();
    pose_cv_.notify_all();
    reconnect_cv_.notify_all();
}

GimbalSnapshot Gimbal::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool fresh = feedback_fresh_locked();
    return {state_, fresh ? mode_ : GimbalMode::IDLE, session_, session_started_, fresh};
}

GimbalMode Gimbal::mode() const {
    return snapshot().mode;
}

GimbalState Gimbal::state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

bool Gimbal::feedback_fresh_locked() const {
    return first_packet_received_ && serial_.is_open() &&
           std::chrono::steady_clock::now() - last_packet_ <= feedback_timeout_;
}

uint64_t Gimbal::session() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return session_;
}

std::chrono::steady_clock::time_point Gimbal::session_started() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return session_started_;
}

std::string Gimbal::str(GimbalMode m) const {
    switch (m) {
    case GimbalMode::IDLE:
        return "IDLE";
    case GimbalMode::AUTO_AIM:
        return "AUTO_AIM";
    case GimbalMode::SMALL_BUFF:
        return "SMALL_BUFF";
    case GimbalMode::BIG_BUFF:
        return "BIG_BUFF";
    default:
        return "INVALID";
    }
}

Eigen::Quaterniond Gimbal::q(std::chrono::steady_clock::time_point t, std::stop_token stop) {
    std::unique_lock<std::mutex> lock(mutex_);
    // 保留完整历史：多个相机帧可能共享同一 IMU 插值区间，查询不能消费样本。
    if (!pose_cv_.wait_for(lock, stop, feedback_timeout_,
                           [&] {
                               return quit_ || !serial_.is_open() ||
                                      (!poses_.empty() && std::get<1>(poses_.back()) >= t);
                           }) ||
        quit_ || stop.stop_requested() || !feedback_fresh_locked() || poses_.empty()) {
        throw std::runtime_error("gimbal pose unavailable or timed out");
    }
    if (t < std::get<1>(poses_.front())) {
        throw std::runtime_error("camera timestamp predates gimbal pose history");
    }
    auto upper =
        std::lower_bound(poses_.begin(), poses_.end(), t,
                         [](const auto& pose, auto stamp) { return std::get<1>(pose) < stamp; });
    // 等待可能由断连唤醒，且串口可在随后的新鲜度检查前重开；仍须确认存在右侧样本。
    if (upper == poses_.end())
        throw std::runtime_error("gimbal pose has no upper timestamp bound");
    if (upper == poses_.begin() || std::get<1>(*upper) == t)
        return std::get<0>(*upper);
    const auto& [q_b, t_b] = *upper;
    const auto& [q_a, t_a] = *std::prev(upper);
    const double interval = std::chrono::duration<double>(t_b - t_a).count();
    if (t_b - t_a > feedback_timeout_) {
        throw std::runtime_error("gimbal pose interval crosses a feedback outage");
    }
    const double ratio = std::chrono::duration<double>(t - t_a).count() / interval;
    return q_a.slerp(ratio, q_b).normalized();
}

VisionToGimbal Gimbal::packet_locked(const Command& command, uint64_t expected_session,
                                    bool* target_control) const {
    // 线上使用 float；有限的 double 也可能在窄化后溢出，需在边界再次检查。
    const auto fits_wire = [](double value) {
        return std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max();
    };
    const bool finite = fits_wire(command.yaw) && fits_wire(command.yaw_vel) &&
                        fits_wire(command.yaw_acc) && fits_wire(command.pitch) &&
                        fits_wire(command.pitch_vel) && fits_wire(command.pitch_acc);
    const bool command_fresh =
        !command.valid_until || std::chrono::steady_clock::now() < *command.valid_until;
    const bool control = command.control && finite && command_fresh && feedback_fresh_locked() &&
                         mode_ == GimbalMode::AUTO_AIM && expected_session == session_;
    if (target_control)
        *target_control = control;
    VisionToGimbal packet{};
    // 当前固件在 mode=0 时仍读取绝对角度；反馈/模式失效时先保持最后测量角度，
    // 新鲜 AUTO_AIM 会话下则优先使用最后有效目标，避免无目标时转向零位。
    packet.yaw = state_.yaw;
    packet.pitch = state_.pitch;
    if (control) {
        constexpr double pitch_min_rad = -0.3;
        constexpr double pitch_max_rad = 0.43888;
        // Planner angles already include the world/IMU transform. Recover the
        // expected change, then add it to feedback once; yaw takes the nearest turn.
        const double yaw_delta = std::remainder(
            command.yaw - static_cast<double>(state_.yaw), 2 * std::acos(-1.0));
        const double pitch_delta = command.pitch - static_cast<double>(state_.pitch);
        packet.yaw = static_cast<float>(static_cast<double>(state_.yaw) + yaw_delta);
        packet.pitch = static_cast<float>(std::clamp(
            static_cast<double>(state_.pitch) + pitch_delta, pitch_min_rad, pitch_max_rad));
        // 规划器 MPC 输出的速度/加速度前馈随控制目标一起下发；非控制与保持分支保持 0。
        packet.yaw_vel = static_cast<float>(command.yaw_vel);
        packet.yaw_acc = static_cast<float>(command.yaw_acc);
        packet.pitch_vel = static_cast<float>(command.pitch_vel);
        packet.pitch_acc = static_cast<float>(command.pitch_acc);
        // 使用实际线上 float 值校验，避免 double 窄化把门限内的角度舍入到门限外。
        // 规划器检查拦截参考，发送边界检查最新实际反馈；两者同时满足才允许开火。
        const double yaw_error = std::remainder(
            static_cast<double>(packet.yaw) - state_.yaw, 2 * std::acos(-1.0));
        const bool aligned =
            std::hypot(yaw_error, static_cast<double>(packet.pitch) - state_.pitch) < fire_thresh_;
        packet.mode = command.shoot && aligned ? 2 : 1;
    } else if (mode_ == GimbalMode::AUTO_AIM && feedback_fresh_locked()) {
        // 无目标或当前指令被拒绝时，继续保持本会话最后一次实际发出的有效目标。
        // 从未有有效目标时保留上面的反馈角度；速度、加速度与开火均保持关闭。
        if (last_target_ && last_target_->session == session_) {
            packet.yaw = last_target_->yaw;
            packet.pitch = last_target_->pitch;
        }
        packet.mode = 1;
    }
    packet.crc16 = tools::get_crc16(reinterpret_cast<const uint8_t*>(&packet),
                                    sizeof(packet) - sizeof(packet.crc16));
    return packet;
}

void Gimbal::send(const Command& command, std::optional<uint64_t> expected_session) {
    // 即便旧调用方未传会话，也在排队前固定会话，防止等待中发生模式切换后重用旧命令。
    const uint64_t requested_session = expected_session.value_or(session());
    std::lock_guard<std::mutex> sending(send_mutex_);
    VisionToGimbal packet{};
    bool packet_is_target = false;
    const auto written = serial_.write(reinterpret_cast<const uint8_t*>(&packet), sizeof(packet),
                  [&](size_t sent, const Serial::WriteAttempt& attempt) {
                      // 只在重新验证和一次非阻塞 write 期间持锁；背压等待不阻塞反馈线程。
                      // 锁顺序固定为 Gimbal 状态锁 → Serial 状态锁，接收回调不持后者。
                      std::lock_guard<std::mutex> lock(mutex_);
                      bool current_is_target = false;
                      const auto current =
                          packet_locked(command, requested_session, &current_is_target);
                      if (sent == 0) {
                          packet = current;
                          packet_is_target = current_is_target;
                          static std::atomic<bool> reported_first_tx{false};
                          if (trace_) {
                              const auto elapsed = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - trace_started_).count();
                              const auto tx_mode = packet.mode;
                              const auto tx_yaw = packet.yaw;
                              const auto tx_yaw_vel = packet.yaw_vel;
                              const auto tx_yaw_acc = packet.yaw_acc;
                              const auto tx_pitch = packet.pitch;
                              const auto tx_pitch_vel = packet.pitch_vel;
                              const auto tx_pitch_acc = packet.pitch_acc;
                              const auto tx_crc = packet.crc16;
                              trace_ << "tx," << elapsed << ',' << static_cast<int>(tx_mode)
                                     << ',' << tx_yaw << ',' << tx_yaw_vel << ',' << tx_yaw_acc
                                     << ',' << tx_pitch << ',' << tx_pitch_vel << ','
                                     << tx_pitch_acc << ',' << tx_crc << ',' << state_.yaw
                                     << ',' << state_.pitch << '\n';
                              if ((++trace_records_ % 20) == 0)
                                  trace_.flush();
                          }
                          if (!reported_first_tx.exchange(true)) {
                              const auto tx_mode = packet.mode;
                              const auto tx_yaw = packet.yaw;
                              const auto tx_pitch = packet.pitch;
                              const auto tx_crc = packet.crc16;
                              LOG_INFO(MODULE,
                                       "[Gimbal] First TX mode={} yaw={:.6f} pitch={:.6f} crc=0x{:04x}",
                                       tx_mode, tx_yaw, tx_pitch, tx_crc);
                          }
                      } else if ((packet.mode != 0 && current.mode == 0) ||
                                 (packet.mode == 2 && current.mode != 2) ||
                                 packet.yaw != current.yaw || packet.pitch != current.pitch) {
                          // 已写出的前缀无法撤回，也不能中途改包；撤销尾部并关闭该串口会话。
                          return false;
                      }
                      // 分片重试中若变成保持指令，即使角度恰好相同，也不能提升为新目标。
                      packet_is_target = packet_is_target && current_is_target;
                      attempt();
                      return true;
                  });
    if (written == sizeof(packet) && packet_is_target) {
        std::lock_guard<std::mutex> lock(mutex_);
        // 完整写入后才提交；串口等待期间发生会话切换或反馈失效时不接纳旧目标。
        if (requested_session == session_ && mode_ == GimbalMode::AUTO_AIM &&
            feedback_fresh_locked()) {
            last_target_ = LastTarget{packet.yaw, packet.pitch, session_};
        }
    }
}

void Gimbal::send(bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch,
                  float pitch_vel, float pitch_acc, std::optional<uint64_t> expected_session) {
    send(Command{.control = control,
                 .shoot = fire,
                 .yaw = yaw,
                 .yaw_vel = yaw_vel,
                 .yaw_acc = yaw_acc,
                 .pitch = pitch,
                 .pitch_vel = pitch_vel,
                 .pitch_acc = pitch_acc},
         expected_session);
}

void Gimbal::read_thread() {
    LOG_INFO(MODULE, "[Gimbal] read_thread started.");

    serial_.recv<GimbalToVision, 0>(
        [this](const GimbalToVision& pkt) {
            auto t = std::chrono::steady_clock::now();
            Eigen::Quaterniond q(pkt.q[0], pkt.q[1], pkt.q[2], pkt.q[3]);
            q.normalize();
            std::lock_guard<std::mutex> lock(mutex_);
            if (trace_) {
                const auto elapsed = std::chrono::duration<double, std::milli>(
                    t - trace_started_).count();
                trace_ << "rx," << elapsed << ',' << static_cast<int>(pkt.mode) << ','
                       << pkt.yaw << ',' << pkt.yaw_vel << ",0," << pkt.pitch << ','
                       << pkt.pitch_vel << ",0,0," << pkt.yaw << ',' << pkt.pitch << '\n';
                if ((++trace_records_ % 20) == 0)
                    trace_.flush();
            }
            poses_.push_back({q, t});
            while (poses_.size() > 1000)
                poses_.pop_front();
            pose_cv_.notify_all();
            const auto previous_mode = mode_;
            const bool resumed = !first_packet_received_ || t - last_packet_ > feedback_timeout_;
            last_packet_ = t;
            state_.received_at = t;
            state_.yaw = pkt.yaw;
            state_.yaw_vel = pkt.yaw_vel;
            state_.pitch = pkt.pitch;
            state_.pitch_vel = pkt.pitch_vel;
            first_packet_received_ = true;
            first_packet_cv_.notify_all();

            switch (pkt.mode) {
            case 0:
                mode_ = GimbalMode::IDLE;
                break;
            case 1:
                mode_ = GimbalMode::AUTO_AIM;
                break;
            case 2:
                mode_ = GimbalMode::SMALL_BUFF;
                break;
            case 3:
                mode_ = GimbalMode::BIG_BUFF;
                break;
            default:
                mode_ = GimbalMode::IDLE;
                break;
            }
            if (resumed || previous_mode != mode_) {
                last_target_.reset();
                ++session_;
                session_started_ = t;
            }
        },
        [](const GimbalToVision& pkt) {
            // 无帧头：CRC 和完整语义同时通过才接受，失败时逐字节重新同步。
            const Eigen::Quaterniond q(pkt.q[0], pkt.q[1], pkt.q[2], pkt.q[3]);
            const double norm = q.norm();
            return pkt.mode <= 3 && std::isfinite(norm) && norm >= 0.5 && norm <= 1.5 &&
                   std::isfinite(pkt.yaw) && std::isfinite(pkt.yaw_vel) &&
                   std::isfinite(pkt.pitch) && std::isfinite(pkt.pitch_vel) &&
                   tools::check_crc16(reinterpret_cast<const uint8_t*>(&pkt), sizeof(pkt));
        });

    auto next_reconnect = std::chrono::steady_clock::now();
    while (!quit_) {
        if (!serial_.is_open()) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                mode_ = GimbalMode::IDLE;
                last_target_.reset();
                // 重连退避必须能被退出打断，配置较长延迟也不能延长析构等待。
                if (reconnect_cv_.wait_until(lock, next_reconnect,
                                             [this] { return quit_.load(); })) {
                    break;
                }
            }
            if (quit_)
                break;
            if (serial_.open(com_port_, baudrate_)) {
                LOG_INFO(MODULE, "[Gimbal] Reconnected serial: {}", com_port_);
            } else {
                LOG_WARN(MODULE, "[Gimbal] Serial reconnect failed: {}", com_port_);
            }
            next_reconnect = std::chrono::steady_clock::now() + reconnect_delay_;
            continue;
        }
        serial_.spin_once();
        if (!serial_.is_open()) {
            next_reconnect = std::chrono::steady_clock::now() + reconnect_delay_;
        }
    }

    pose_cv_.notify_all();
    LOG_INFO(MODULE, "[Gimbal] read_thread stopped.");
}

} // namespace io
