#include "app/auto_aim/config.hpp"
#include "app/auto_aim/yolos/model_runtime.hpp"
#include "vision_fixture.hpp"

#include <algorithm>
#include <iostream>
#include <opencv2/dnn.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected configuration path");
        const auto settings = app::auto_aim::load_vision_config(argv[1]);
        ov::Core core;
        std::cout << "CPU runtime default="
                  << core.get_property("CPU", ov::hint::inference_precision) << '\n';
        // 模拟支持 BF16 的 CI CPU 默认值，复用生产编译策略验证真实模型。
        core.set_property("CPU", ov::hint::inference_precision(ov::element::bf16));
        auto model = app::auto_aim::detail::compile_yolov8(
            core, core.read_model(settings.yolo.model_path), "CPU");
        const auto image = vision_fixture::hero_image();
        const auto blob = cv::dnn::blobFromImage(image, 1.0 / 255, {}, {}, true);
        auto request = model.create_infer_request();
        request.set_input_tensor(ov::Tensor(ov::element::f32, {1, 3, 480, 640}, blob.ptr<float>()));
        request.infer();
        const auto output = request.get_output_tensor();
        if (output.get_shape() != ov::Shape({1, 14, 6300}))
            throw std::runtime_error("Unexpected YOLO output shape");
        const auto* data = output.data<const float>();
        const float confidence = *std::max_element(data + 5 * 6300, data + 6 * 6300);
        const auto precision = model.get_property(ov::hint::inference_precision);
        std::cout << "CPU default=bf16, compiled=" << precision
                  << ", red hero confidence=" << confidence << '\n';
        if (!(confidence > 0.8f))
            throw std::runtime_error("CPU precision default lost the real-model positive fixture");
        if (precision != ov::element::f32)
            throw std::runtime_error("YOLO inference must use the validated FP32 policy");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
