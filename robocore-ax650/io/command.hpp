#ifndef TGU_ROBOCORE_2027_COMMAND_HPP
#define TGU_ROBOCORE_2027_COMMAND_HPP
#pragma once

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace io {

struct Command {
    // yaw/pitch 为与云台反馈同基准的绝对角度 rad，角速度为 rad/s，角加速度为 rad/s²。
    // horizon_distance 为 m；control=false 时发送边界保持最近反馈角度并禁射。
    bool control = false;
    bool shoot = false;
    double yaw = 0.0;
    double yaw_vel = 0.0;
    double yaw_acc = 0.0;
    double pitch = 0.0;
    double pitch_vel = 0.0;
    double pitch_acc = 0.0;
    double horizon_distance = 0.0;
    // 本机单调时钟的最后有效时刻，不在线上传输；排队期间过期的控制命令必须停控。
    std::optional<std::chrono::steady_clock::time_point> valid_until = std::nullopt;
};

// RM27_Infantry vision.h：小端 IEEE754，无帧头；双向帧均带 CRC16。
struct __attribute__((packed)) GimbalToVision {
    uint8_t mode = 0;
    float q[4]{}; // wxyz
    float yaw = 0; // rad
    float yaw_vel = 0; // rad/s
    float pitch = 0; // rad
    float pitch_vel = 0; // rad/s
    uint16_t crc16 = 0;
};

struct __attribute__((packed)) VisionToGimbal {
    uint8_t mode = 0;
    float yaw = 0;        // rad，绝对目标角（线上字段名为 yaw_delta）
    float yaw_vel = 0;    // rad/s，角速度前馈
    float yaw_acc = 0;    // rad/s²，角加速度前馈
    float pitch = 0;      // rad，绝对目标角（线上字段名为 pitch_delta）
    float pitch_vel = 0;  // rad/s，角速度前馈
    float pitch_acc = 0;  // rad/s²，角加速度前馈
    uint16_t crc16 = 0;
};

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(GimbalToVision) == 35 && offsetof(GimbalToVision, crc16) == 33);
static_assert(sizeof(VisionToGimbal) == 27 && offsetof(VisionToGimbal, pitch) == 13 &&
              offsetof(VisionToGimbal, crc16) == 25);

enum class GimbalMode { IDLE, AUTO_AIM, SMALL_BUFF, BIG_BUFF };

struct GimbalState {
    // 本机单调时钟的接收时间，不属于串口线上协议。
    std::chrono::steady_clock::time_point received_at{};
    float yaw = 0;
    float yaw_vel = 0;
    float pitch = 0;
    float pitch_vel = 0;
    float bullet_speed = 0;
    uint16_t bullet_count = 0;
};

// 一次加锁读取同一时刻的反馈与会话，避免分别查询时混用两个控制周期。
// 失联时保留最后一帧数值供诊断，但 mode 降为 IDLE，feedback_fresh 为 false。
struct GimbalSnapshot {
    GimbalState state;
    GimbalMode mode = GimbalMode::IDLE;
    uint64_t session = 0;
    std::chrono::steady_clock::time_point session_started{};
    bool feedback_fresh = false;
};

} // namespace io

#endif // TGU_ROBOCORE_2027_COMMAND_HPP
