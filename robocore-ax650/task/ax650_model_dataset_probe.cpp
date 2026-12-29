#include "app/auto_aim/ax650/engine.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    if (argc != 4) {
        std::cerr << "ax650_model_dataset_probe MODEL JPEG_DIRECTORY OUTPUT_DIRECTORY\n";
        return 2;
    }
    try {
        const fs::path input_dir(argv[2]), output_dir(argv[3]);
        fs::create_directories(output_dir);
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(input_dir))
            if (entry.path().extension() == ".jpg" || entry.path().extension() == ".jpeg")
                files.push_back(entry.path());
        std::sort(files.begin(), files.end());
        if (files.empty())
            throw std::runtime_error("No JPEG images in input directory");
        app::auto_aim::ax650::Engine model;
        model.load(argv[1], 640, 480, 14, 6300, {4, 2, 8});
        std::uint64_t successful = 0;
        double total_ms = 0;
        for (std::size_t i = 0; i < files.size(); ++i) {
            const auto image = cv::imread(files[i].string());
            if (image.empty() || image.type() != CV_8UC3 || image.cols != 640 || image.rows != 480)
                throw std::runtime_error("JPEG violates 640x480 BGR image contract: " +
                                         files[i].filename().string());
            const auto output = model.infer_bgr(image);
            if (!cv::checkRange(output))
                throw std::runtime_error("NPU returned nonfinite logits");
            const auto filename = files[i].stem().string() + ".f32";
            std::ofstream result(output_dir / filename, std::ios::binary);
            result.write(reinterpret_cast<const char*>(output.data),
                         static_cast<std::streamsize>(output.total() * output.elemSize()));
            if (!result)
                throw std::runtime_error("Could not write NPU output: " + filename);
            ++successful;
            total_ms += app::auto_aim::ax650::inference_sample.engine_ms;
            if ((i + 1) % 50 == 0 || i + 1 == files.size())
                std::cout << "frames=" << i + 1 << '/' << files.size() << " npu_ok=" << successful
                          << " latest_ms=" << app::auto_aim::ax650::inference_sample.engine_ms
                          << '\n';
        }
        std::cout << "frames=" << successful << " mean_npu_ms=" << total_ms / successful << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
