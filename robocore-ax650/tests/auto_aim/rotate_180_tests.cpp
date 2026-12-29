#include "tools/rotate_180.hpp"

#include <array>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

void fill(cv::Mat& image, std::mt19937& random) {
    const auto bytes = image.cols * image.elemSize();
    for (int y = 0; y < image.rows; ++y) {
        auto* row = image.ptr<unsigned char>(y);
        for (std::size_t x = 0; x < bytes; ++x)
            row[x] = static_cast<unsigned char>(random());
    }
}

cv::Mat reference(const cv::Mat& source) {
    cv::Mat result(source.size(), source.type());
    const auto pixel_size = source.elemSize();
    for (int y = 0; y < source.rows; ++y)
        for (int x = 0; x < source.cols; ++x)
            std::memcpy(result.ptr(y) + x * pixel_size,
                        source.ptr(source.rows - 1 - y) + (source.cols - 1 - x) * pixel_size,
                        pixel_size);
    return result;
}

void equal(const cv::Mat& actual, const cv::Mat& expected, const std::string& message) {
    require(actual.size() == expected.size() && actual.type() == expected.type(), message);
    const auto bytes = actual.cols * actual.elemSize();
    for (int y = 0; y < actual.rows; ++y)
        require(std::memcmp(actual.ptr(y), expected.ptr(y), bytes) == 0,
                message + " at row " + std::to_string(y));
}

void check(cv::Size size, int type, bool roi, std::mt19937& random) {
    cv::Mat storage(size.height + (roi ? 5 : 0), size.width + (roi ? 7 : 0), type,
                    cv::Scalar::all(0xa7));
    cv::Mat image = roi ? storage(cv::Rect(3, 2, size.width, size.height)) : storage;
    fill(image, random);
    const auto original_storage = storage.clone();
    const auto original = image.clone();
    const auto expected = reference(original);
    auto* const address = image.data;
    const auto step = image.step[0];
    auto opencv = original.clone();
    cv::rotate(opencv, opencv, cv::ROTATE_180);
    equal(opencv, expected, "Independent pixel reference differs from cv::rotate");

    tools::rotate_180(image);
    require(image.data == address && image.step[0] == step,
            "Rotation replaced the original image storage or row step");
    equal(image, expected, "Rotation differs from the independent pixel reference");
    auto expected_storage = original_storage.clone();
    if (roi)
        expected.copyTo(expected_storage(cv::Rect(3, 2, size.width, size.height)));
    else
        expected.copyTo(expected_storage);
    equal(storage, expected_storage, "Rotation wrote outside the image ROI");

    tools::rotate_180(image);
    equal(storage, original_storage, "Two rotations failed to restore the image or ROI border");
    require(image.data == address && image.step[0] == step,
            "Second rotation replaced the original image storage or row step");
}

} // namespace

int main() {
    try {
        std::mt19937 random(0x180c3);
        const std::array types{CV_8UC1, CV_8UC3, CV_8UC4};
        const std::array edge_sizes{1, 2, 3, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65};
        std::vector<cv::Size> sizes;
        for (const int width : edge_sizes)
            for (const int height : edge_sizes)
                sizes.emplace_back(width, height);
        for (int i = 0; i < 100; ++i)
            sizes.emplace_back(1 + random() % 321, 1 + random() % 257);
        sizes.emplace_back(1440, 1080);
        sizes.emplace_back(640, 512);
        std::size_t checked = 0;
        for (const int type : types)
            for (const auto size : sizes)
                for (const bool roi : {false, true}) {
                    check(size, type, roi, random);
                    ++checked;
                }
        std::cout << "PASS fast_rotate_check cases=" << checked
                  << " types=C1,C3,C4 layouts=continuous,ROI"
                     " checks=reference,opencv,borders,double_rotation,address,step\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL fast_rotate_check: " << error.what() << '\n';
        return 1;
    }
}
