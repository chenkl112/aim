#include "usbcamera.hpp"

#include "tools/opencv_worker_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "tools/logger.hpp"
#include "tools/rotate_180.hpp"

#ifdef ROBOCORE_MVS
#include <MvCameraControl.h>
#endif

namespace io {

static constexpr const char* MODULE = "USB_CAM";
static constexpr double MAX_CAPTURE_FPS = 200.0;

static double normalize_fps(double fps) {
    return fps > 0.0 ? std::clamp(fps, 1.0, MAX_CAPTURE_FPS) : MAX_CAPTURE_FPS;
}

USBCamera::USBCamera(int device_index, int width, int height, double fps)
    : USBCamera(CameraConfig{device_index, width, height, fps}) {}

USBCamera::USBCamera(const std::string& source, int width, int height, double fps)
    : USBCamera(CameraConfig{source, width, height, fps}) {}

USBCamera::USBCamera(const std::variant<int, std::string>& source, int width, int height,
                     double fps)
    : USBCamera(CameraConfig{source, width, height, fps}) {}

USBCamera::USBCamera(const CameraConfig& config)
    : source_(config.source), width_(config.width), height_(config.height),
      fps_(normalize_fps(config.fps)), exposure_us_(config.exposure_us), gain_db_(config.gain_db),
      mvs_unlimited_(config.fps <= 0) {
    validate(config);
    open(source_, width_, height_, fps_, exposure_us_);
    thread_ = std::thread(&USBCamera::capture_thread, this);
}

USBCamera::~USBCamera() {
    stop();
    if (thread_.joinable())
        thread_.join();
    close_mvs();
    if (cap_.isOpened())
        cap_.release();
}

void USBCamera::stop() {
    quit_ = true;
    frame_cv_.notify_all();
}

bool USBCamera::is_mvs_source() const {
    const auto* path = std::get_if<std::string>(&source_);
    return path && (path->rfind("mvs://", 0) == 0 || *path == "mvs" || *path == "hikrobot");
}

void USBCamera::open(const std::variant<int, std::string>& src, int width, int height,
                     double fps, double exposure_us) {
    if (is_mvs_source()) {
#ifdef ROBOCORE_MVS
        open_mvs(std::get<std::string>(src), width, height, fps, exposure_us);
#else
        LOG_ERROR(MODULE, "[USBCamera] MVS source requested but this build has no MVS SDK");
        ok_ = false;
#endif
        return;
    }

    bool opened = false;
    if (std::holds_alternative<int>(src)) {
        opened = cap_.open(std::get<int>(src), cv::CAP_V4L2);
        if (!opened)
            opened = cap_.open(std::get<int>(src));
    } else {
        const auto& path = std::get<std::string>(src);
        if (path.starts_with("/dev/video")) {
            opened = cap_.open(path, cv::CAP_V4L2);
        } else {
            opened = cap_.open(
                path, cv::CAP_FFMPEG,
                {cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 1000, cv::CAP_PROP_READ_TIMEOUT_MSEC, 500});
        }
    }

    if (!opened) {
        LOG_ERROR(MODULE, "[USBCamera] Failed to open source");
        ok_ = false;
        return;
    }

    if (width > 0)
        cap_.set(cv::CAP_PROP_FRAME_WIDTH, width);
    if (height > 0)
        cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height);
    cap_.set(cv::CAP_PROP_FPS, normalize_fps(fps));
    cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);

    LOG_INFO(MODULE, "[USBCamera] opened {}x{} @{}fps",
             static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)),
             static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)), cap_.get(cv::CAP_PROP_FPS));
    ok_ = true;
}

#ifdef ROBOCORE_MVS
void USBCamera::open_mvs(const std::string& source, int width, int height, double fps,
                         double exposure_us) {
    close_mvs();

    MV_CC_DEVICE_INFO_LIST devices{};
    int code = MV_CC_EnumDevices(MV_USB_DEVICE, &devices);
    if (code != MV_OK || devices.nDeviceNum == 0) {
        LOG_ERROR(MODULE, "[USBCamera] MVS enumerate failed: 0x{:08x}, devices={}", code,
                  devices.nDeviceNum);
        ok_ = false;
        return;
    }

    std::string requested;
    if (source.rfind("mvs://", 0) == 0)
        requested = source.substr(6);

    MV_CC_DEVICE_INFO* selected = nullptr;
    for (unsigned int i = 0; i < devices.nDeviceNum; ++i) {
        auto* info = devices.pDeviceInfo[i];
        if (!info || info->nTLayerType != MV_USB_DEVICE)
            continue;
        const auto* serial =
            reinterpret_cast<const char*>(info->SpecialInfo.stUsb3VInfo.chSerialNumber);
        const auto* model =
            reinterpret_cast<const char*>(info->SpecialInfo.stUsb3VInfo.chModelName);
        if (requested.empty() || requested == serial || requested == model) {
            selected = info;
            break;
        }
    }
    if (!selected) {
        LOG_ERROR(MODULE, "[USBCamera] MVS camera '{}' not found ({} USB devices)", requested,
                  devices.nDeviceNum);
        ok_ = false;
        return;
    }

    auto fail = [&](const char* operation, int result) {
        LOG_ERROR(MODULE, "[USBCamera] MVS {} failed: 0x{:08x}", operation, result);
        close_mvs();
        ok_ = false;
    };

    code = MV_CC_CreateHandleWithoutLog(&mvs_handle_, selected);
    if (code != MV_OK) {
        fail("CreateHandle", code);
        return;
    }
    code = MV_CC_OpenDevice(mvs_handle_, MV_ACCESS_Exclusive, 0);
    if (code != MV_OK) {
        fail("OpenDevice", code);
        return;
    }

    const auto set_enum = [&](const char* key, unsigned int value) {
        return MV_CC_SetEnumValue(mvs_handle_, key, value);
    };
    const auto set_int = [&](const char* key, unsigned int value) {
        return MV_CC_SetIntValue(mvs_handle_, key, value);
    };
    for (const auto& setting : {std::pair{"TriggerMode", 0u},
                                std::pair{"AcquisitionMode", 2u},
                                std::pair{"ExposureAuto", 0u},
                                std::pair{"GainAuto", gain_db_ ? 0u : 2u}}) {
        code = set_enum(setting.first, setting.second);
        if (code != MV_OK) {
            fail(setting.first, code);
            return;
        }
    }
    if (gain_db_) {
        MVCC_FLOATVALUE gain_range{};
        code = MV_CC_GetFloatValue(mvs_handle_, "Gain", &gain_range);
        if (code != MV_OK) {
            fail("Gain range", code);
            return;
        }
        if (!std::isfinite(gain_range.fMin) || !std::isfinite(gain_range.fMax) ||
            gain_range.fMin > gain_range.fMax || *gain_db_ < gain_range.fMin ||
            *gain_db_ > gain_range.fMax) {
            LOG_ERROR(MODULE,
                      "[USBCamera] camera.gain_db={} is outside device Gain range [{}, {}] dB",
                      *gain_db_, gain_range.fMin, gain_range.fMax);
            close_mvs();
            ok_ = false;
            return;
        }
        code = MV_CC_SetFloatValue(mvs_handle_, "Gain", static_cast<float>(*gain_db_));
        if (code != MV_OK) {
            fail("Gain", code);
            return;
        }
    }
    if (width > 0) {
        code = set_int("OffsetX", 0);
        if (code == MV_OK)
            code = set_int("OffsetY", 0);
        if (code == MV_OK)
            code = set_int("Width", static_cast<unsigned int>(width));
        if (code == MV_OK)
            code = set_int("Height", static_cast<unsigned int>(height));
        if (code != MV_OK) {
            fail("ROI", code);
            return;
        }
    }
    if (exposure_us > 0.0) {
        code = MV_CC_SetFloatValue(mvs_handle_, "ExposureTime", static_cast<float>(exposure_us));
        if (code != MV_OK) {
            fail("ExposureTime", code);
            return;
        }
    }
    // MVS 非正 FPS 明确关闭设备帧率限速；不能先归一化为 200 再误设一个新上限。
    code = MV_CC_SetBoolValue(mvs_handle_, "AcquisitionFrameRateEnable", !mvs_unlimited_);
    if (code == MV_OK && !mvs_unlimited_)
        code = MV_CC_SetFloatValue(mvs_handle_, "AcquisitionFrameRate",
                                   static_cast<float>(std::clamp(fps, 1.0, 200.0)));
    if (code != MV_OK) {
        fail("AcquisitionFrameRate", code);
        return;
    }

    MVCC_INTVALUE payload{};
    code = MV_CC_GetIntValue(mvs_handle_, "PayloadSize", &payload);
    if (code != MV_OK || payload.nCurValue == 0) {
        fail("PayloadSize", code != MV_OK ? code : -1);
        return;
    }
    mvs_payload_size_ = payload.nCurValue;
    mvs_buffer_.resize(mvs_payload_size_);
    MVCC_INTVALUE actual_width{}, actual_height{};
    if (MV_CC_GetIntValue(mvs_handle_, "Width", &actual_width) == MV_OK)
        mvs_width_ = static_cast<int>(actual_width.nCurValue);
    else
        mvs_width_ = width;
    if (MV_CC_GetIntValue(mvs_handle_, "Height", &actual_height) == MV_OK)
        mvs_height_ = static_cast<int>(actual_height.nCurValue);
    else
        mvs_height_ = height;

    code = MV_CC_StartGrabbing(mvs_handle_);
    if (code != MV_OK) {
        fail("StartGrabbing", code);
        return;
    }
    // 读取设备实际值，区分配置请求与相机接受的曝光、增益及自动模式。
    MVCC_FLOATVALUE actual_exposure{}, actual_gain{}, actual_fps{};
    MVCC_ENUMVALUE actual_gain_auto{};
    bool actual_frame_rate_enabled = false;
    code = MV_CC_GetFloatValue(mvs_handle_, "ExposureTime", &actual_exposure);
    if (code != MV_OK) {
        fail("ExposureTime readback", code);
        return;
    }
    code = MV_CC_GetFloatValue(mvs_handle_, "Gain", &actual_gain);
    if (code != MV_OK) {
        fail("Gain readback", code);
        return;
    }
    code = MV_CC_GetEnumValue(mvs_handle_, "GainAuto", &actual_gain_auto);
    if (code != MV_OK) {
        fail("GainAuto readback", code);
        return;
    }
    code = MV_CC_GetFloatValue(mvs_handle_, "AcquisitionFrameRate", &actual_fps);
    if (code != MV_OK) {
        fail("AcquisitionFrameRate readback", code);
        return;
    }
    code = MV_CC_GetBoolValue(mvs_handle_, "AcquisitionFrameRateEnable",
                              &actual_frame_rate_enabled);
    if (code != MV_OK) {
        fail("AcquisitionFrameRateEnable readback", code);
        return;
    }
    if (actual_frame_rate_enabled != !mvs_unlimited_) {
        LOG_ERROR(MODULE,
                  "[USBCamera] AcquisitionFrameRateEnable readback={} does not match requested {}",
                  actual_frame_rate_enabled, !mvs_unlimited_);
        close_mvs();
        ok_ = false;
        return;
    }
    const auto* actual_serial =
        reinterpret_cast<const char*>(selected->SpecialInfo.stUsb3VInfo.chSerialNumber);
    // 接受的 AcquisitionFrameRate 不等于传感器最终帧率；可选节点不支持时只跳过。
    const auto log_float_node = [&](const char* key) {
        MVCC_FLOATVALUE value{};
        const int result = MV_CC_GetFloatValue(mvs_handle_, key, &value);
        if (result == MV_OK)
            LOG_INFO(MODULE, "[USBCamera] MVS {}={} range=[{}, {}]", key,
                     value.fCurValue, value.fMin, value.fMax);
        else
            LOG_DEBUG(MODULE, "[USBCamera] MVS optional {} unavailable: 0x{:08x}", key,
                      result);
    };
    const auto log_int_node = [&](const char* key) {
        MVCC_INTVALUE value{};
        const int result = MV_CC_GetIntValue(mvs_handle_, key, &value);
        if (result == MV_OK)
            LOG_INFO(MODULE, "[USBCamera] MVS {}={} range=[{}, {}]", key,
                     value.nCurValue, value.nMin, value.nMax);
        else
            LOG_DEBUG(MODULE, "[USBCamera] MVS optional {} unavailable: 0x{:08x}", key,
                      result);
    };
    const auto log_enum_node = [&](const char* key) {
        MVCC_ENUMVALUE value{};
        const int result = MV_CC_GetEnumValue(mvs_handle_, key, &value);
        if (result == MV_OK)
            LOG_INFO(MODULE, "[USBCamera] MVS {}={}", key, value.nCurValue);
        else
            LOG_DEBUG(MODULE, "[USBCamera] MVS optional {} unavailable: 0x{:08x}", key,
                      result);
    };
    for (const char* key : {"ResultingFrameRate", "AcquisitionResultingFrameRate",
                            "ResultingFrameRateAbs"})
        log_float_node(key);
    for (const char* key : {"PayloadSize", "DeviceLinkThroughputLimit",
                            "DeviceLinkCurrentThroughput", "GevTimestampTickFrequency",
                            "TimestampTickFrequency"})
        log_int_node(key);
    for (const char* key : {"PixelFormat", "DeviceLinkThroughputLimitMode", "TriggerMode"})
        log_enum_node(key);
    mvs_last_frame_ = std::chrono::steady_clock::now();
    ++mvs_generation_;
    ok_ = true;
    LOG_INFO(MODULE,
             "[USBCamera] MVS opened {}x{} AcquisitionFrameRateNode={}fps AcquisitionFrameRateEnable={} "
             "ExposureTime={}us Gain={}dB GainAuto={} "
             "requested_fps={} serial={}",
             mvs_width_, mvs_height_, actual_fps.fCurValue, actual_frame_rate_enabled,
             actual_exposure.fCurValue, actual_gain.fCurValue, actual_gain_auto.nCurValue,
             mvs_unlimited_ ? std::string("unlimited") : std::to_string(fps), actual_serial);
}

void USBCamera::close_mvs() {
    if (!mvs_handle_)
        return;
    MV_CC_StopGrabbing(mvs_handle_);
    MV_CC_CloseDevice(mvs_handle_);
    MV_CC_DestroyHandle(mvs_handle_);
    mvs_handle_ = nullptr;
    mvs_buffer_.clear();
    mvs_payload_size_ = 0;
    mvs_width_ = 0;
    mvs_height_ = 0;
    ok_ = false;
}

bool USBCamera::read_mvs(cv::Mat& image) {
    if (!mvs_handle_)
        return false;

    static const bool profile_enabled = [] {
        const char* value = std::getenv("AX650_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    using ProfileClock = std::chrono::steady_clock;
    struct ReadProfile {
        std::uint64_t generation = 0;
        ProfileClock::time_point started{};
        ProfileClock::time_point previous_delivery{};
        std::uint32_t previous_frame_id = 0;
        std::uint64_t previous_device_ticks = 0;
        bool previous_frame_valid = false;
        std::uint64_t interval_samples = 0;
        std::uint64_t device_delta_samples = 0;
        std::uint64_t skipped_frames = 0;
        std::uint64_t repeated_frames = 0;
        std::uint64_t counter_resets = 0;
        double delivery_interval_ms = 0;
        double delivery_interval_max_ms = 0;
        double device_delta_ticks = 0;
        std::uint64_t frames = 0;
        double sdk_ms = 0.0;
        double color_ms = 0.0;
        double rotate_ms = 0.0;
        double sdk_max_ms = 0.0;
        double color_max_ms = 0.0;
        double rotate_max_ms = 0.0;
    };
    static thread_local ReadProfile profile;
    const auto generation = mvs_generation_.load(std::memory_order_relaxed);
    if (profile.generation != generation) {
        profile = {};
        profile.generation = generation;
    }
    MV_FRAME_OUT frame{};
    const auto sdk_started = profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};
    const int code = MV_CC_GetImageBuffer(mvs_handle_, &frame, 100);
    const auto sdk_finished = profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};
    if (code != MV_OK)
        return false;
    // FreeImageBuffer 可能修改帧结构；在归还 SDK 缓冲区前复制设备元数据。
    const std::uint32_t frame_id = frame.stFrameInfo.nFrameNum;
    const std::uint64_t device_ticks =
        (static_cast<std::uint64_t>(frame.stFrameInfo.nDevTimeStampHigh) << 32) |
        frame.stFrameInfo.nDevTimeStampLow;
    const auto pixel_type = frame.stFrameInfo.enPixelType;

    const auto release = [&] {
        const int release_code = MV_CC_FreeImageBuffer(mvs_handle_, &frame);
        if (release_code != MV_OK)
            LOG_WARN(MODULE, "[USBCamera] MVS FreeImageBuffer failed: 0x{:08x}",
                     release_code);
    };

    if (!frame.pBufAddr || frame.stFrameInfo.nWidth != mvs_width_ ||
        frame.stFrameInfo.nHeight != mvs_height_ ||
        frame.stFrameInfo.nFrameLen <
            static_cast<unsigned int>(mvs_width_ * mvs_height_)) {
        release();
        return false;
    }

    cv::Mat raw(mvs_height_, mvs_width_, CV_8UC1, frame.pBufAddr);
    const bool compressed_sp25 = width_ == 640 && height_ == 512;
    cv::Mat conversion_input = raw;
    cv::Mat reduced_raw;
    if (compressed_sp25) {
        cv::resize(raw, reduced_raw, cv::Size(640, 480), 0, 0, cv::INTER_AREA);
        conversion_input = reduced_raw;
    }
    const auto color_started = profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};
    if (pixel_type != PixelType_Gvsp_BayerRG8 && pixel_type != PixelType_Gvsp_Mono8) {
        LOG_ERROR(MODULE, "[USBCamera] MVS unsupported pixel format 0x{:08x}",
                  static_cast<unsigned int>(pixel_type));
        release();
        return false;
    }
    {
        tools::OpenCVWorkerGuard cv_workers;
        if (pixel_type == PixelType_Gvsp_BayerRG8)
            cv::cvtColor(conversion_input, image, cv::COLOR_BayerBG2BGR);
        else
            cv::cvtColor(raw, image, cv::COLOR_GRAY2BGR);
    }
    const auto color_finished = profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};
    // cvtColor 已生成独立的 BGR 存储，后续缩放和旋转不再访问 SDK 原始帧。
    // 提前归还帧，避免在旋转期间继续占用相机的取流缓冲节点。
    release();

    if (compressed_sp25)
        cv::resize(image, image, cv::Size(640, 512), 0, 0, cv::INTER_LINEAR);
    // The camera is physically inverted. Keep detector coordinates upright.
    const auto rotate_started = profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};
    tools::rotate_180(image);
    const auto rotate_finished = profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};

    if (profile_enabled) {
        if (profile.started == ProfileClock::time_point{})
            profile.started = sdk_started;
        if (profile.previous_delivery != ProfileClock::time_point{}) {
            const double interval = std::chrono::duration<double, std::milli>(
                                        sdk_finished - profile.previous_delivery).count();
            ++profile.interval_samples;
            profile.delivery_interval_ms += interval;
            profile.delivery_interval_max_ms =
                std::max(profile.delivery_interval_max_ms, interval);
        }
        if (profile.previous_frame_valid) {
            // 无符号差同时处理正常的 uint32 帧号回绕；过大跳变另记为计数器重置。
            const std::uint32_t difference = frame_id - profile.previous_frame_id;
            if (difference == 0)
                ++profile.repeated_frames;
            else if (difference < 10000000)
                profile.skipped_frames += difference - 1;
            else
                ++profile.counter_resets;
            if (device_ticks >= profile.previous_device_ticks) {
                ++profile.device_delta_samples;
                profile.device_delta_ticks +=
                    static_cast<double>(device_ticks - profile.previous_device_ticks);
            }
        }
        profile.previous_delivery = sdk_finished;
        profile.previous_frame_id = frame_id;
        profile.previous_device_ticks = device_ticks;
        profile.previous_frame_valid = true;
        const double sdk_ms =
            std::chrono::duration<double, std::milli>(sdk_finished - sdk_started).count();
        const double color_ms =
            std::chrono::duration<double, std::milli>(color_finished - color_started).count();
        const double rotate_ms =
            std::chrono::duration<double, std::milli>(rotate_finished - rotate_started).count();
        ++profile.frames;
        profile.sdk_ms += sdk_ms;
        profile.color_ms += color_ms;
        profile.rotate_ms += rotate_ms;
        profile.sdk_max_ms = std::max(profile.sdk_max_ms, sdk_ms);
        profile.color_max_ms = std::max(profile.color_max_ms, color_ms);
        profile.rotate_max_ms = std::max(profile.rotate_max_ms, rotate_ms);
        if (rotate_finished - profile.started >= std::chrono::seconds(2)) {
            const double count = static_cast<double>(profile.frames);
            LOG_INFO(MODULE,
                     "Camera stages frames={} sdk_mean_ms={:.3f} color_mean_ms={:.3f} "
                     "rotate_mean_ms={:.3f} sdk_max_ms={:.3f} color_max_ms={:.3f} "
                     "rotate_max_ms={:.3f} sdk_delivery_interval_mean_ms={:.3f} "
                     "sdk_delivery_interval_max_ms={:.3f} frame_id={} frame_gaps={} "
                     "frame_repeats={} counter_resets={} device_ticks={} device_delta_ticks_mean={:.1f}",
                     profile.frames, profile.sdk_ms / count, profile.color_ms / count,
                     profile.rotate_ms / count, profile.sdk_max_ms, profile.color_max_ms,
                     profile.rotate_max_ms,
                     profile.interval_samples ? profile.delivery_interval_ms / profile.interval_samples : 0,
                     profile.delivery_interval_max_ms, frame_id, profile.skipped_frames,
                     profile.repeated_frames, profile.counter_resets, device_ticks,
                     profile.device_delta_samples ? profile.device_delta_ticks / profile.device_delta_samples : 0);
            const auto previous_delivery = profile.previous_delivery;
            const auto previous_frame_id = profile.previous_frame_id;
            const auto previous_device_ticks = profile.previous_device_ticks;
            profile = {};
            profile.generation = generation;
            profile.started = rotate_finished;
            profile.previous_delivery = previous_delivery;
            profile.previous_frame_id = previous_frame_id;
            profile.previous_device_ticks = previous_device_ticks;
            profile.previous_frame_valid = true;
        }
    }

    mvs_last_frame_ = std::chrono::steady_clock::now();
    static std::atomic<bool> reported_first_frame{false};
    if (!reported_first_frame.exchange(true))
        LOG_INFO(MODULE, "[USBCamera] MVS first frame {}x{} pixel=0x{:08x}", mvs_width_,
                 mvs_height_, static_cast<unsigned int>(pixel_type));
    return !image.empty();
}

#else
void USBCamera::open_mvs(const std::string&, int, int, double, double) {}
void USBCamera::close_mvs() {}
bool USBCamera::read_mvs(cv::Mat&) { return false; }
#endif

void USBCamera::capture_thread() {
    const bool profile_enabled = [] {
        const char* value = std::getenv("AX650_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    auto profile_started = std::chrono::steady_clock::time_point{};
    std::uint64_t profile_frames = 0;
    double profile_read_sum_ms = 0.0;
    double profile_read_max_ms = 0.0;
    double profile_publish_sum_ms = 0.0;
    double profile_publish_max_ms = 0.0;
    double profile_interval_sum_ms = 0.0;
    double profile_interval_max_ms = 0.0;
    std::uint64_t profile_intervals = 0;
    auto previous_capture_started = std::chrono::steady_clock::time_point{};
    while (!quit_) {
        try {
            if (is_mvs_source()) {
                if (!mvs_handle_) {
                    open(source_, width_, height_, fps_, exposure_us_);
                    // 重开后的统计重新起算，避免把断流和重连时间计入正常帧间隔。
                    profile_started = {};
                    previous_capture_started = {};
                    profile_frames = profile_intervals = 0;
                    profile_read_sum_ms = profile_read_max_ms = 0;
                    profile_publish_sum_ms = profile_publish_max_ms = 0;
                    profile_interval_sum_ms = profile_interval_max_ms = 0;
                    if (!mvs_handle_)
                        std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    continue;
                }
                const auto capture_started = std::chrono::steady_clock::now();
                if (profile_enabled && profile_started == std::chrono::steady_clock::time_point{})
                    profile_started = capture_started;
                if (profile_enabled &&
                    previous_capture_started != std::chrono::steady_clock::time_point{}) {
                    const double interval = std::chrono::duration<double, std::milli>(
                                                capture_started - previous_capture_started).count();
                    ++profile_intervals;
                    profile_interval_sum_ms += interval;
                    profile_interval_max_ms = std::max(profile_interval_max_ms, interval);
                }
                previous_capture_started = capture_started;
                cv::Mat img;
                if (!read_mvs(img)) {
                    if (std::chrono::steady_clock::now() - mvs_last_frame_ >
                        std::chrono::seconds(3)) {
                        LOG_WARN(MODULE, "[USBCamera] MVS frame timeout, reopening");
                        close_mvs();
                    }
                    continue;
                }
                const auto t = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    latest_frame_ = std::make_shared<cv::Mat>(std::move(img));
                    latest_timestamp_ = t;
                    ++frame_sequence_;
                }
                frame_cv_.notify_one();
                if (profile_enabled) {
                    const auto published = std::chrono::steady_clock::now();
                    const double read_ms =
                        std::chrono::duration<double, std::milli>(t - capture_started).count();
                    const double publish_ms =
                        std::chrono::duration<double, std::milli>(published - t).count();
                    ++profile_frames;
                    profile_read_sum_ms += read_ms;
                    profile_read_max_ms = std::max(profile_read_max_ms, read_ms);
                    profile_publish_sum_ms += publish_ms;
                    profile_publish_max_ms = std::max(profile_publish_max_ms, publish_ms);
                    const double elapsed =
                        std::chrono::duration<double>(t - profile_started).count();
                    if (elapsed >= 2.0) {
                        LOG_INFO(MODULE,
                                 "Capture profile frames={} fps={:.2f} read_mean_ms={:.3f} "
                                 "read_max_ms={:.3f} publish_mean_ms={:.3f} publish_max_ms={:.3f} "
                                 "capture_interval_mean_ms={:.3f} capture_interval_max_ms={:.3f}",
                                 profile_frames, static_cast<double>(profile_frames) / elapsed,
                                 profile_read_sum_ms / static_cast<double>(profile_frames),
                                 profile_read_max_ms,
                                 profile_publish_sum_ms / static_cast<double>(profile_frames),
                                 profile_publish_max_ms,
                                 profile_intervals ? profile_interval_sum_ms / profile_intervals : 0,
                                 profile_interval_max_ms);
                        profile_started = t;
                        profile_frames = 0;
                        profile_read_sum_ms = 0.0;
                        profile_read_max_ms = 0.0;
                        profile_publish_sum_ms = profile_publish_max_ms = 0;
                        profile_interval_sum_ms = profile_interval_max_ms = 0;
                        profile_intervals = 0;
                    }
                }
                // MVS 由设备配置决定产帧速率（非正 FPS 表示设备帧率不限）。
                // 直接由阻塞式 GetImageBuffer 等待下一帧，避免再次 sleep 的时钟粒度
                // 可能把 12.5 ms 帧周期量化为 20 ms，也避免在 SDK 中积压旧帧。
                continue;
            }

            if (!cap_.isOpened()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                open(source_, width_, height_, fps_, exposure_us_);
                continue;
            }

            const auto capture_started = std::chrono::steady_clock::now();
            cv::Mat img;
            bool got = false;
            if (cap_.getBackendName() == "V4L2") {
                std::vector<cv::VideoCapture> streams{cap_};
                std::vector<int> ready;
                if (!cv::VideoCapture::waitAny(streams, ready, 50'000'000))
                    continue;
                got = cap_.retrieve(img);
            } else {
                got = cap_.read(img);
            }
            auto t = std::chrono::steady_clock::now();

            if (!got || img.empty()) {
                LOG_WARN(MODULE, "[USBCamera] read failed, reopening...");
                cap_.release();
                ok_ = false;
                continue;
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                latest_frame_ = std::make_shared<cv::Mat>(std::move(img));
                latest_timestamp_ = t;
                ++frame_sequence_;
            }
            frame_cv_.notify_one();

            const auto frame_period = std::chrono::duration<double>(1.0 / fps_);
            const auto next_frame =
                capture_started +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(frame_period);
            std::this_thread::sleep_until(next_frame);
        } catch (const std::exception& error) {
            LOG_ERROR(MODULE, "Camera capture failed: {}", error.what());
            cap_.release();
            close_mvs();
            ok_ = false;
        }
    }
}

void USBCamera::read(cv::Mat& img, std::chrono::steady_clock::time_point& timestamp) {
    static const bool profile_enabled = [] {
        const char* value = std::getenv("AX650_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    using Clock = std::chrono::steady_clock;
    struct DeliveryProfile {
        std::uint64_t generation = 0;
        Clock::time_point started{};
        std::uint64_t calls = 0, frames = 0, timeouts = 0, skipped = 0;
        double wait_ms = 0, wait_max_ms = 0, age_ms = 0, age_max_ms = 0;
    };
    static thread_local DeliveryProfile profile;
    const auto generation = mvs_generation_.load(std::memory_order_relaxed);
    if (profile.generation != generation) {
        profile = {};
        profile.generation = generation;
    }
    const auto waiting = profile_enabled ? Clock::now() : Clock::time_point{};
    std::unique_lock<std::mutex> lock(mutex_);
    frame_cv_.wait_for(lock, std::chrono::milliseconds(50),
                       [this] { return quit_ || frame_sequence_ != consumed_sequence_; });
    const auto ready = profile_enabled ? Clock::now() : Clock::time_point{};
    if (quit_) {
        img.release();
        return;
    }
    const bool got_frame = frame_sequence_ != consumed_sequence_;
    std::uint64_t skipped = 0;
    double age_ms = 0;
    if (got_frame) {
        img = *latest_frame_;
        timestamp = latest_timestamp_;
        if (consumed_sequence_ != 0 && frame_sequence_ > consumed_sequence_)
            skipped = frame_sequence_ - consumed_sequence_ - 1;
        consumed_sequence_ = frame_sequence_;
        if (profile_enabled)
            age_ms = std::chrono::duration<double, std::milli>(ready - timestamp).count();
    } else {
        img.release();
    }
    // 日志和统计不占用生产者发布帧的互斥锁。
    lock.unlock();
    if (profile_enabled) {
        if (profile.started == Clock::time_point{})
            profile.started = waiting;
        const double waited_ms =
            std::chrono::duration<double, std::milli>(ready - waiting).count();
        ++profile.calls;
        profile.wait_ms += waited_ms;
        profile.wait_max_ms = std::max(profile.wait_max_ms, waited_ms);
        if (got_frame) {
            ++profile.frames;
            profile.skipped += skipped;
            profile.age_ms += age_ms;
            profile.age_max_ms = std::max(profile.age_max_ms, age_ms);
        } else {
            ++profile.timeouts;
        }
        if (ready - profile.started >= std::chrono::seconds(2)) {
            LOG_INFO(MODULE,
                     "Camera delivery profile read_calls={} frames={} timeouts={} "
                     "consumer_skipped={} wait_mean_ms={:.3f} wait_max_ms={:.3f} "
                     "publish_to_read_mean_ms={:.3f} publish_to_read_max_ms={:.3f}",
                     profile.calls, profile.frames, profile.timeouts, profile.skipped,
                     profile.wait_ms / profile.calls, profile.wait_max_ms,
                     profile.frames ? profile.age_ms / profile.frames : 0, profile.age_max_ms);
            profile = {};
            profile.generation = generation;
            profile.started = ready;
        }
    }
}

} // namespace io
