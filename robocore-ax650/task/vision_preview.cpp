#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <opencv2/opencv.hpp>

#include "app/auto_aim/armor_image.hpp"
#include "app/auto_aim/classifier.hpp"
#include "app/auto_aim/config.hpp"
#include "app/auto_aim/yolo.hpp"
#include "io/usbcamera/usbcamera.hpp"

namespace {
std::atomic<bool> interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop_signal(int) { interrupted.store(true, std::memory_order_relaxed); }
constexpr const char* window_name = "ARMOR VISION PREVIEW";

std::string armor_name(app::auto_aim::ArmorName name) {
    return app::auto_aim::ARMOR_NAMES.at(static_cast<std::size_t>(name));
}
} // namespace

// 纯视觉入口：仅打开相机和模型，不构造云台设备，也不启动串口或控制线程。
int main(int argc, char** argv) {
    std::signal(SIGINT, stop_signal);
    std::signal(SIGTERM, stop_signal);
    const char* keys =
        "{help h | | 输出帮助 }"
        "{@config | config/ax650_rm27.toml | 配置路径 }"
        "{image | | 单张图像路径；不打开相机 }"
        "{frames | 0 | 处理帧数；0 表示持续运行 }"
        "{headless | false | 不显示窗口 }"
        "{output-dir | | 保存最新原图、标注和分类结果 }";
    try {
        cv::CommandLineParser cli(argc, argv, keys);
        if (cli.has("help")) {
            cli.printMessage();
            return 0;
        }
        const auto config_path = cli.get<std::string>("@config");
        const auto image_path = cli.get<std::string>("image");
        const auto output_dir = cli.get<std::string>("output-dir");
        const auto max_frames = cli.get<int>("frames");
        const bool headless = cli.get<bool>("headless");
        if (!cli.check() || max_frames < 0) {
            cli.printErrors();
            return 2;
        }
        const auto config = app::auto_aim::load_auto_aim_config(config_path);
        const char* thread_setting = std::getenv("AX650_CV_THREADS");
        const int threads = thread_setting ? std::stoi(thread_setting) : 2;
        if (threads < 1 || threads > 8)
            throw std::invalid_argument("AX650_CV_THREADS must be between 1 and 8");
        cv::setNumThreads(threads);
        app::auto_aim::YOLO detector(config.yolo, config.classifier, false);
        app::auto_aim::Classifier classifier(config.classifier);
        std::unique_ptr<io::USBCamera> camera;
        cv::Mat fixed_image;
        if (image_path.empty())
            camera = std::make_unique<io::USBCamera>(config.camera);
        else {
            fixed_image = cv::imread(image_path);
            if (fixed_image.empty())
                throw std::runtime_error("Cannot read preview image: " + image_path);
        }
        if (!output_dir.empty())
            std::filesystem::create_directories(output_dir);
        if (!headless) {
            cv::namedWindow(window_name, cv::WINDOW_NORMAL);
            cv::setWindowProperty(window_name, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
        }
        std::cout << "VISION ONLY: camera + detector + independent digit classifier; no UART\n"
                  << std::flush;
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        auto last_report = started - std::chrono::seconds(1);
        auto last_display = last_report;
        int frames = 0;
        std::uint64_t classifier_calls = 0;
        while (!interrupted.load(std::memory_order_relaxed)) {
            cv::Mat image;
            Clock::time_point timestamp;
            if (camera)
                camera->read(image, timestamp);
            else
                image = fixed_image;
            if (image.empty())
                continue;
            const auto armors = detector.detect(image);
            cv::Mat overlay = image.clone();
            std::string records;
            for (const auto& armor : armors) {
                auto digit = armor;
                digit.pattern = app::auto_aim::extract_armor_pattern(image, armor.points);
                classifier.classify(digit);
                ++classifier_calls;
                const bool agree = armor.name == digit.name;
                const cv::Scalar color = agree ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 200, 255);
                for (int i = 0; i < 4; ++i) {
                    cv::line(overlay, armor.points[i], armor.points[(i + 1) % 4], color, 3,
                             cv::LINE_AA);
                    cv::putText(overlay, std::to_string(i + 1), armor.points[i],
                                cv::FONT_HERSHEY_SIMPLEX, .6, color, 2, cv::LINE_AA);
                }
                const auto label = std::format("{} model:{} {:.2f} digit:{} {:.2f}",
                    app::auto_aim::COLORS.at(static_cast<std::size_t>(armor.color)),
                    armor_name(armor.name), armor.confidence, armor_name(digit.name),
                    digit.confidence);
                cv::putText(overlay, label,
                            cv::Point(std::max(0, armor.box.x), std::max(85, armor.box.y - 15)),
                            cv::FONT_HERSHEY_SIMPLEX, .7, color, 2, cv::LINE_AA);
                if (!records.empty())
                    records += ',';
                records += std::format(
                    "{{\"color\":\"{}\",\"detector\":\"{}\",\"detector_confidence\":{},"
                    "\"classifier\":\"{}\",\"classifier_confidence\":{},\"points\":[",
                    app::auto_aim::COLORS.at(static_cast<std::size_t>(armor.color)),
                    armor_name(armor.name), armor.confidence, armor_name(digit.name),
                    digit.confidence);
                for (int i = 0; i < 4; ++i) {
                    if (i)
                        records += ',';
                    records += std::format("[{},{}]", armor.points[i].x, armor.points[i].y);
                }
                records += "]}";
            }
            ++frames;
            const auto now = Clock::now();
            const double fps = frames / std::chrono::duration<double>(now - started).count();
            const auto header = std::format("VISION ONLY  detected={}  {:.1f} FPS", armors.size(), fps);
            cv::rectangle(overlay, cv::Rect(0, 0, overlay.cols, std::min(60, overlay.rows)),
                          cv::Scalar::all(0), -1);
            cv::putText(overlay, header, {15, 40}, cv::FONT_HERSHEY_SIMPLEX, .9,
                        cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
            if (now - last_report >= std::chrono::seconds(1) || !camera) {
                const auto report = std::format(
                    "{{\"frame\":{},\"fps\":{},\"classifier_calls\":{},\"detections\":[{}]}}",
                    frames, fps, classifier_calls, records);
                std::cout << report << '\n' << std::flush;
                if (!output_dir.empty()) {
                    const std::filesystem::path directory(output_dir);
                    cv::imwrite((directory / "latest-raw.jpg").string(), image);
                    cv::imwrite((directory / "latest-overlay.jpg").string(), overlay);
                    std::ofstream(directory / "latest.json") << report << '\n';
                    if (!armors.empty()) {
                        cv::imwrite((directory / "detected-raw.jpg").string(), image);
                        cv::imwrite((directory / "detected-overlay.jpg").string(), overlay);
                        std::ofstream(directory / "detected.json") << report << '\n';
                    }
                }
                last_report = now;
            }
            if (!headless && now - last_display >= std::chrono::milliseconds(33)) {
                // 保持相机图像比例，画面中的框只表示检测结果。
                // 仅提亮屏幕副本，检测、分类和保存的原图均使用原始亮度。
                static const cv::Mat display_gamma_lut = [] {
                    cv::Mat lut(1, 256, CV_8UC1);
                    for (int value = 0; value < 256; ++value)
                        lut.at<unsigned char>(0, value) = cv::saturate_cast<unsigned char>(
                            255.0 * std::pow(static_cast<double>(value) / 255.0, 0.65));
                    return lut;
                }();
                cv::Mat bright_display;
                cv::LUT(overlay, display_gamma_lut, bright_display);
                cv::imshow(window_name, bright_display);
                const int key = cv::waitKey(1) & 0xff;
                if (key == 27 || key == 'q')
                    break;
                last_display = now;
            }
            if ((max_frames > 0 && frames >= max_frames) || (!camera && max_frames == 0))
                break;
        }
        if (camera)
            camera->stop();
        if (!headless)
            cv::destroyAllWindows();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Vision preview failed: " << error.what() << '\n';
        return 1;
    }
}
