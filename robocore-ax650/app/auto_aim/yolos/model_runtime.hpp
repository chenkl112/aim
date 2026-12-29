#pragma once

#include <memory>
#include <openvino/openvino.hpp>
#include <string>

namespace app::auto_aim::detail {

inline ov::CompiledModel compile_yolov8(ov::Core& core, const std::shared_ptr<ov::Model>& model,
                                        const std::string& device) {
    // BF16 中间计算会使已验证的装甲板正例漏检；不要继承随 CPU 变化的默认精度。
    return core.compile_model(model, device,
                              ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                              ov::hint::inference_precision(ov::element::f32));
}

} // namespace app::auto_aim::detail
