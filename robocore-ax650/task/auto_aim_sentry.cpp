#include <atomic>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <optional>
#include <stdexcept>
#include <opencv2/core.hpp>

#include "app/auto_aim/config.hpp"
#include "auto_aim_runtime.hpp"
#include "tools/logger.hpp"

namespace {
constexpr const char* MODULE = "AUTO_AIM_SENTRY";
constexpr const char* KEYS = "{help h usage ? |                      | 输出命令行参数说明 }"
                             "{no-gimbal | false | 固定相机模式运行完整算法，不打开云台串口 }"
                             "{fixed-qw | 1 | 固定 IMU 四元数 w }"
                             "{fixed-qx | 0 | 固定 IMU 四元数 x }"
                             "{fixed-qy | 0 | 固定 IMU 四元数 y }"
                             "{fixed-qz | 0 | 固定 IMU 四元数 z }"
#ifdef ROBOCORE_AX650
                             "{@config-path  | config/ax650_rm27.toml | TOML 配置文件路径 }";
#else
                             "{@config-path  | config/auto_aim.toml | TOML 配置文件路径 }";
#endif

static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> interrupted{false};

// 信号处理函数只写无锁原子值，停止线程和发送停控由正常执行路径完成。
void stop_signal(int) {
    interrupted.store(true, std::memory_order_relaxed);
}
} // namespace

int main(int argc, char* argv[]) {
    std::signal(SIGINT, stop_signal);
    std::signal(SIGTERM, stop_signal);
    try {
        cv::CommandLineParser cli(argc, argv, KEYS);
        if (cli.has("help")) {
            cli.printMessage();
            return 0;
        }
        const auto path = cli.get<std::string>("@config-path");
        const bool no_gimbal = cli.get<bool>("no-gimbal");
        const Eigen::Quaterniond fixed_q(cli.get<double>("fixed-qw"), cli.get<double>("fixed-qx"),
                                         cli.get<double>("fixed-qy"), cli.get<double>("fixed-qz"));
        if (!cli.check()) {
            cli.printErrors();
            return 1;
        }
        const auto config = app::auto_aim::load_auto_aim_config(path);
        if (config.solver.max_reprojection_error == 0 && !no_gimbal)
            throw std::invalid_argument("Disabling the reprojection limit requires --no-gimbal=true");
#ifdef ROBOCORE_AX650
        const char* setting = std::getenv("AX650_CV_THREADS");
        const int threads = setting ? std::stoi(setting) : 2;
        if (threads < 1 || threads > 8)
            throw std::invalid_argument("AX650_CV_THREADS must be between 1 and 8");
        cv::setNumThreads(threads);
#endif
        std::optional<Eigen::Quaterniond> fixed_orientation;
        if (no_gimbal) {
            if (!fixed_q.coeffs().allFinite() || fixed_q.norm() < 1e-6)
                throw std::invalid_argument("Fixed camera quaternion must be finite and nonzero");
            fixed_orientation = fixed_q.normalized();
            if (config.solver.max_reprojection_error == 0)
                LOG_INFO(MODULE, "PnP maximum reprojection error disabled in fixed-camera mode");
        }
        task::AutoAimRuntime runtime(config, fixed_orientation);
        return runtime.run(interrupted);
    } catch (const std::exception& error) {
        LOG_ERROR(MODULE, "Fatal error: {}", error.what());
        return 1;
    }
}
