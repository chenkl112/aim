#include "engine.hpp"

#include "tools/opencv_worker_guard.hpp"

#include <ax_engine_api.h>
#include <ax_sys_api.h>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace app::auto_aim::ax650 {
namespace {
void checked(int value, const char* operation) {
    if (value != 0)
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(value));
}
struct Runtime {
    Runtime() {
        checked(AX_SYS_Init(), "AX_SYS_Init");
        AX_ENGINE_NPU_ATTR_T attr{};
        attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
        const auto result = AX_ENGINE_Init(&attr);
        if (result != 0) {
            AX_SYS_Deinit();
            checked(result, "AX_ENGINE_Init");
        }
    }
    ~Runtime() {
        AX_ENGINE_Deinit();
        AX_SYS_Deinit();
    }
};
std::shared_ptr<Runtime> runtime() {
    static auto value = std::make_shared<Runtime>();
    return value;
}
} // namespace

struct Engine::Impl {
    std::shared_ptr<Runtime> owner;
    AX_ENGINE_HANDLE handle{};
    AX_ENGINE_IO_T io{};
    std::vector<AX_ENGINE_IO_BUFFER_T> input, output;
    std::vector<std::size_t> partitions;
    std::vector<bool> transposed_output;
    std::vector<char> model;
    std::size_t width{}, height{}, features{}, candidates{}, input_channels{};
    cv::Mat rgb, result;
    ~Impl() {
        for (auto& b : input)
            if (b.pVirAddr)
                AX_SYS_MemFree(b.phyAddr, b.pVirAddr);
        for (auto& b : output)
            if (b.pVirAddr)
                AX_SYS_MemFree(b.phyAddr, b.pVirAddr);
        if (handle)
            AX_ENGINE_DestroyHandle(handle);
    }
};
Engine::Engine() = default;
Engine::~Engine() = default;

void Engine::load(const std::string& path, std::size_t width, std::size_t height,
                  std::size_t features, std::size_t candidates, std::vector<std::size_t> partitions,
                  std::size_t input_channels) {
    if (input_channels != 1 && input_channels != 3)
        throw std::invalid_argument("AX650 input must be GRAY8 or RGB888");
    auto next = std::make_unique<Impl>();
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Cannot open AX650 model: " + path);
    next->model.assign(std::istreambuf_iterator<char>(stream), {});
    if (next->model.empty())
        throw std::runtime_error("Empty AX650 model: " + path);
    next->owner = runtime();
    checked(AX_ENGINE_CreateHandle(&next->handle, next->model.data(), next->model.size()),
            "AX_ENGINE_CreateHandle");
    checked(AX_ENGINE_CreateContext(next->handle), "AX_ENGINE_CreateContext");
    AX_ENGINE_IO_INFO_T* info = nullptr;
    checked(AX_ENGINE_GetIOInfo(next->handle, &info), "AX_ENGINE_GetIOInfo");
    if (partitions.empty())
        partitions = {features};
    if (info->nInputSize != 1 || info->nOutputSize != partitions.size() ||
        info->pInputs[0].nSize != width * height * input_channels ||
        std::accumulate(partitions.begin(), partitions.end(), std::size_t{0}) != features)
        throw std::runtime_error("AX650 model I/O does not match the configured YOLO contract");
    for (unsigned i = 0; i < info->nOutputSize; ++i) {
        const auto& meta = info->pOutputs[i];
        if (meta.eDataType != AX_ENGINE_DT_FLOAT32)
            throw std::runtime_error("AX650 model output must be dequantized FP32");
        std::vector<int> shape;
        for (unsigned j = 0; j < meta.nShapeSize; ++j)
            if (meta.pShape[j] != 1)
                shape.push_back(meta.pShape[j]);
        const auto part = partitions[i];
        if (meta.nSize != part * candidates * sizeof(float))
            throw std::runtime_error("AX650 output byte size mismatch");
        if (shape == std::vector<int>{static_cast<int>(part), static_cast<int>(candidates)} ||
            (candidates == 1 && shape == std::vector<int>{static_cast<int>(part)}))
            next->transposed_output.push_back(false);
        else if (shape == std::vector<int>{static_cast<int>(candidates), static_cast<int>(part)})
            next->transposed_output.push_back(true);
        else
            throw std::runtime_error("AX650 model output partition shape mismatch");
    }
    next->partitions = std::move(partitions);
    next->width = width;
    next->height = height;
    next->features = features;
    next->candidates = candidates;
    next->input_channels = input_channels;
    next->input.resize(1);
    next->output.resize(info->nOutputSize);
    auto allocate = [](AX_ENGINE_IO_BUFFER_T& b, unsigned size, bool cached) {
        AX_U64 physical = 0;
        b.nSize = size;
        checked(cached ? AX_SYS_MemAllocCached(&physical, &b.pVirAddr, size, 128,
                                               reinterpret_cast<const AX_S8*>("robocore-aim"))
                       : AX_SYS_MemAlloc(&physical, &b.pVirAddr, size, 128,
                                         reinterpret_cast<const AX_S8*>("robocore-aim")),
                "AX_SYS_MemAlloc");
        b.phyAddr = physical;
    };
    allocate(next->input[0], info->pInputs[0].nSize, true);
    next->rgb = cv::Mat(static_cast<int>(height), static_cast<int>(width),
                        input_channels == 3 ? CV_8UC3 : CV_8UC1, next->input[0].pVirAddr);
    for (unsigned i = 0; i < info->nOutputSize; ++i)
        allocate(next->output[i], info->pOutputs[i].nSize, true);
    next->io.nInputSize = 1;
    next->io.nOutputSize = static_cast<AX_U32>(next->output.size());
    next->io.pInputs = next->input.data();
    next->io.pOutputs = next->output.data();
    impl_ = std::move(next);
}

cv::Mat Engine::infer_bgr(const cv::Mat& image) {
    if (!impl_ || impl_->input_channels != 3)
        throw std::invalid_argument("AX650 model does not accept BGR images");
    return infer(image);
}

cv::Mat Engine::infer_gray(const cv::Mat& image) {
    if (!impl_ || impl_->input_channels != 1)
        throw std::invalid_argument("AX650 model does not accept grayscale images");
    return infer(image);
}

cv::Mat Engine::infer(const cv::Mat& image) {
    if (!impl_ || image.type() != (impl_->input_channels == 3 ? CV_8UC3 : CV_8UC1) ||
        image.cols != static_cast<int>(impl_->width) ||
        image.rows != static_cast<int>(impl_->height))
        throw std::invalid_argument("AX650 inference input violates configured image contract");
    inference_sample.success = false;
    const auto input_started = std::chrono::steady_clock::now();
    {
        tools::OpenCVWorkerGuard cv_workers;
        if (impl_->input_channels == 3)
            cv::cvtColor(image, impl_->rgb, cv::COLOR_BGR2RGB);
        else
            image.copyTo(impl_->rgb);
    }
    auto& input = impl_->input[0];
    checked(AX_SYS_MflushCache(input.phyAddr, input.pVirAddr, input.nSize), "AX_SYS_MflushCache");
    const auto started = std::chrono::steady_clock::now();
    inference_sample.input_ms =
        std::chrono::duration<double, std::milli>(started - input_started).count();
    const auto result = AX_ENGINE_RunSync(impl_->handle, &impl_->io);
    inference_sample.engine_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    ++inference_sample.calls;
    inference_sample.success = result == 0;
    checked(result, "AX_ENGINE_RunSync");
    const auto output_started = std::chrono::steady_clock::now();
    std::vector<cv::Mat> rows;
    rows.reserve(impl_->output.size());
    for (std::size_t i = 0; i < impl_->output.size(); ++i) {
        auto& b = impl_->output[i];
        checked(AX_SYS_MinvalidateCache(b.phyAddr, b.pVirAddr, b.nSize), "AX_SYS_MinvalidateCache");
        const auto part = impl_->partitions[i];
        auto* values = static_cast<float*>(b.pVirAddr);
        if (impl_->transposed_output[i]) {
            cv::Mat row;
            cv::transpose(cv::Mat(static_cast<int>(impl_->candidates), static_cast<int>(part),
                                  CV_32F, values),
                          row);
            rows.push_back(row);
        } else
            rows.emplace_back(static_cast<int>(part), static_cast<int>(impl_->candidates), CV_32F,
                              values);
    }
    cv::vconcat(rows, impl_->result);
    inference_sample.output_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - output_started)
            .count();
    return impl_->result;
}
} // namespace app::auto_aim::ax650
