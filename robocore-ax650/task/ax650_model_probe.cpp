#include "app/auto_aim/ax650/engine.hpp"
#include "app/auto_aim/ax650/profile.hpp"
#include "app/auto_aim/yolo.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <vector>
int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "ax650_model_probe MODEL IMAGE OUTPUT [CONFIG]\n";
        return 2;
    }
    try {
        app::auto_aim::ax650::Engine model;
        model.load(argv[1], 640, 480, 14, 6300, {4, 2, 8});
        auto image = cv::imread(argv[2]);
        if (image.empty())
            return 3;
        cv::Mat output;
        for (int i = 0; i < 5; ++i)
            output = model.infer_bgr(image);
        if (!cv::checkRange(output))
            throw std::runtime_error("NPU returned non-finite logits");
        auto* values = output.ptr<float>();
        for (int channel = 0; channel < 14; ++channel) {
            auto* row = values + channel * 6300;
            float maximum = *std::max_element(row, row + 6300);
            int index = static_cast<int>(std::max_element(row, row + 6300) - row);
            std::cerr << "channel=" << channel << " max=" << maximum << " index=" << index << "\n";
        }
        std::ofstream file(argv[3], std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.data), output.total() * output.elemSize());
        if (argc == 5) {
            const auto config = app::auto_aim::load_auto_aim_config(argv[4]);
            app::auto_aim::YOLO detector(config.yolo, config.classifier, false);
            const auto detections = detector.detect(image);
            std::cout << "classified_detections=" << detections.size() << '\n';
            for (const auto& armor : detections)
                std::cout << "id=" << app::auto_aim::ARMOR_NAMES[armor.name]
                          << " confidence=" << armor.confidence << '\n';
        }
        std::cout << "rows=" << output.rows << " cols=" << output.cols
                  << " npu_ms=" << app::auto_aim::ax650::inference_sample.engine_ms << '\n';
        return file.good() ? 0 : 4;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
