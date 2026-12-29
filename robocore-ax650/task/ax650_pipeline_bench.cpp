#include "app/auto_aim/ax650/engine.hpp"
#include "app/auto_aim/ax650/profile.hpp"
#include "app/auto_aim/yolo.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "ax650_pipeline_bench CONFIG ITERATIONS IMAGE...\n";
        return 2;
    }
    try {
        const auto config = app::auto_aim::load_auto_aim_config(argv[1]);
        const int count = std::max(1, std::stoi(argv[2]));
        std::vector<cv::Mat> images;
        for (int i = 3; i < argc; ++i) {
            images.push_back(cv::imread(argv[i]));
            if (images.back().empty())
                throw std::runtime_error("Cannot read benchmark image");
        }
        for (int threads : {1, 2, 4, 8}) {
            cv::setNumThreads(threads);
            app::auto_aim::YOLO detector(config.yolo, config.classifier, false);
            double total = 0, input = 0, npu = 0, output = 0, classifier = 0;
            std::uint64_t detections = 0, classifier_calls = 0;
            std::vector<double> samples;
            for (int i = -10; i < count; ++i) {
                app::auto_aim::ax650::classifier_ms = 0;
                app::auto_aim::ax650::classifier_calls = 0;
                const auto start = std::chrono::steady_clock::now();
                const auto result = detector.detect(images[(i + 12) % images.size()]);
                const auto elapsed = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - start)
                                         .count();
                if (i < 0)
                    continue;
                const auto sample = app::auto_aim::ax650::inference_sample;
                total += elapsed;
                samples.push_back(elapsed);
                input += sample.input_ms;
                npu += sample.engine_ms;
                output += sample.output_ms;
                classifier += app::auto_aim::ax650::classifier_ms;
                classifier_calls += app::auto_aim::ax650::classifier_calls;
                detections += result.size();
            }
            std::sort(samples.begin(), samples.end());
            std::cout << "{\"threads\":" << threads << ",\"frames\":" << count
                      << ",\"detector_ms\":" << total / count
                      << ",\"detector_p95_ms\":" << samples[(count - 1) * 95 / 100]
                      << ",\"input_ms\":" << input / count << ",\"npu_ms\":" << npu / count
                      << ",\"output_ms\":" << output / count
                      << ",\"classifier_ms\":" << classifier / count
                      << ",\"classifier_calls\":" << classifier_calls
                      << ",\"detections\":" << detections << "}" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
