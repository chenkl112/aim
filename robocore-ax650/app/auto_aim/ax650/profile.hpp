#pragma once
#include <cstdint>
namespace app::auto_aim::ax650 {
// 单个识别线程每帧清零；分类仍采用仓库原来的 OpenCV DNN 实现。
inline thread_local double classifier_ms = 0;
inline thread_local std::uint64_t classifier_calls = 0;
inline thread_local double classifier_npu_ms = 0;
inline thread_local std::uint64_t classifier_npu_calls = 0;
inline thread_local std::uint64_t classifier_npu_total = 0;
} // namespace app::auto_aim::ax650
