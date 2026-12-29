#include "app/auto_aim/ax650/engine.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        cv::setNumThreads(8);
        app::auto_aim::ax650::Engine engine;
        engine.load(argv[1], 32, 32, 9, 1, {}, 1);
        auto cpu = cv::dnn::readNetFromONNX(argv[2]);
        std::vector<std::filesystem::path> files;
        for (const auto& item : std::filesystem::directory_iterator(argv[3]))
            if (item.path().extension() == ".png")
                files.push_back(item.path());
        std::sort(files.begin(), files.end());
        int matches = 0, gates = 0;
        double maximum_error = 0, npu_ms = 0;
        for (const auto& path : files) {
            const auto image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
            cpu.setInput(cv::dnn::blobFromImage(image, 1.0 / 255));
            const auto expected = cpu.forward().reshape(1, 1).clone();
            const auto actual = engine.infer_gray(image).reshape(1, 1);
            if (!cv::checkRange(actual))
                throw std::runtime_error("Classifier returned nonfinite logits");
            cv::Point a, b;
            cv::minMaxLoc(expected, nullptr, nullptr, nullptr, &a);
            cv::minMaxLoc(actual, nullptr, nullptr, nullptr, &b);
            matches += a.x == b.x;
            auto confidence = [](const cv::Mat& logits) {
                double maximum;
                cv::minMaxLoc(logits, nullptr, &maximum);
                cv::Mat probabilities;
                cv::exp(logits - maximum, probabilities);
                return 1.0 / cv::sum(probabilities)[0];
            };
            const auto cpu_confidence = confidence(expected), npu_confidence = confidence(actual);
            gates += (cpu_confidence > .8) == (npu_confidence > .8);
            const auto difference = cv::norm(expected, actual, cv::NORM_INF);
            maximum_error = std::max(maximum_error, difference);
            npu_ms += app::auto_aim::ax650::inference_sample.engine_ms;
            std::cout << "{\"file\":\"" << path.filename().string() << "\",\"cpu_label\":" << a.x
                      << ",\"npu_label\":" << b.x << ",\"max_logit_difference\":" << difference
                      << ",\"cpu_confidence\":" << cpu_confidence
                      << ",\"npu_confidence\":" << npu_confidence
                      << ",\"npu_ms\":" << app::auto_aim::ax650::inference_sample.engine_ms
                      << "}\n";
        }
        if (files.empty())
            throw std::runtime_error("No classifier inputs");
        std::cout << "{\"frames\":" << files.size() << ",\"matching_labels\":" << matches
                  << ",\"matching_threshold_decisions\":" << gates
                  << ",\"max_logit_difference\":" << maximum_error
                  << ",\"mean_npu_ms\":" << npu_ms / files.size() << "}\n";
        return matches == static_cast<int>(files.size()) && gates == matches ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
