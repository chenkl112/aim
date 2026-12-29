#ifndef TGU_ROBOCORE_2027_ROTATE_180_HPP
#define TGU_ROBOCORE_2027_ROTATE_180_HPP
#pragma once

#include <opencv2/core.hpp>
#include <utility>

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#endif

namespace tools {

inline void rotate_180(cv::Mat& image) {
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    if (image.dims <= 2 && image.type() == CV_8UC3 && image.isContinuous() && !image.empty()) {
        auto* left = image.ptr<unsigned char>();
        auto remaining = image.total();
        auto* right = left + remaining * 3;
        while (remaining >= 32) {
            right -= 16 * 3;
            auto first = vld3q_u8(left);
            auto last = vld3q_u8(right);
            for (int channel = 0; channel < 3; ++channel) {
                const auto a = vrev64q_u8(first.val[channel]);
                const auto b = vrev64q_u8(last.val[channel]);
                first.val[channel] = vextq_u8(a, a, 8);
                last.val[channel] = vextq_u8(b, b, 8);
            }
            // Both endpoint blocks are loaded before either is overwritten.
            vst3q_u8(left, last);
            vst3q_u8(right, first);
            left += 16 * 3;
            remaining -= 32;
        }
        while (remaining > 1) {
            right -= 3;
            for (int channel = 0; channel < 3; ++channel)
                std::swap(left[channel], right[channel]);
            left += 3;
            remaining -= 2;
        }
        return;
    }
#endif
    cv::rotate(image, image, cv::ROTATE_180);
}

} // namespace tools

#endif // TGU_ROBOCORE_2027_ROTATE_180_HPP
