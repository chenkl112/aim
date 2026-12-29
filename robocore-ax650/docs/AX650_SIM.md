# AX650 本地仿真适配

本适配基于 `auto-aim-v0.1` 的 `e4b287fe4169b46f07a36399d2d2033df5658d0b`。仓库默认 `main` 的自瞄部分是空入口。检测网络使用仓库原有的 `yolov8_640x480.xml/.bin`，转换后在 AX650 NPU 上执行；数字分类使用原有 `tiny_resnet.onnx` 的结构和训练权重，经 MSE 量化后同样在 NPU 上执行；原 CPU 分类器作为可选后端保留。PnP、尺寸判断、EKF 和 TinyMPC 保留原算法及阈值。

视频来自电脑本地 Gazebo 的 640×480 相机，经 JPEG 和专用 USB 数据口发送到板端。UART4 以 921600 baud 交换仿真云台反馈及控制命令。目标真值只由仿真器用于场景与命中统计，不进入板端识别、跟踪或规划。

## 构建与切换

板端需要 AXERA SDK 的 `/soc/include`、`/soc/lib`，OpenCV、Eigen、nlohmann-json，以及支持 C++20 `std::format` 的编译器。本机已经建立独立 GCC 13 环境，避免替换板卡系统 GCC 11：

```bash
bash scripts/ax650/build_board.sh
```

脚本默认使用 `/root/Projects/aim/robocore-toolchain`。私有运行库目录 `/root/Projects/aim/robocore-runtime` 只放 `libstdc++.so.6`、`libgcc_s.so.1`，不把整套工具链的 `lib` 注入系统。构建最后会执行 `ldd -r`，应没有 `not found` 或未解析符号。

在板端切换仿真应用：

```bash
bash scripts/ax650/select_sim.sh tgu
# 恢复原先保留的 SHtech 应用：
bash scripts/ax650/select_sim.sh shtech
```

从电脑部署当前工作副本并构建，可运行 `python3 scripts/ax650/deploy.py root@板卡地址 --identity ~/.ssh/板卡密钥`。脚本不复制 Git 历史、电脑依赖环境或构建目录。首次使用仍须先准备上述板端依赖；部署后用切换脚本启动。

两个应用共用临时 systemd 单元 `ax650-sim-aim`，不会同时占用 UART4 和 USB。项目路径可通过脚本中注明的环境变量覆盖。该单元和 USB Device 角色均不是开机持久配置；本适配没有改写启动分区。

原电脑端仿真工程的 `scripts/manage_ax650_native.py start` 启动 Gazebo、UART/USB 桥与 Web。页面和参数接口是 `http://127.0.0.1:8088`、`/api/status`、`/api/parameters`。画面是 `/stream/aim`、`/stream/overview`、`/stream/recognition`。局域网访问使用电脑实际 IP 的 8088 端口。

## 模型生成

当前检测模型为 `assets/yolov8_ax650_isolated_scores.axmodel`，SHA256 为 `772ae66b083e2c29acc56d7939b456410ef8c248b9ed0e91f29886a21c59b80b`。原来的 `yolov8_ax650.axmodel` 保留作为回退。原模型及转换产物的哈希见 `scripts/ax650/model/provenance.json`。

导出环境需要 OpenVINO、openvino2onnx、numpy 和 **onnx 1.17.0**。编译环境使用 Pulsar2 8.0，commit `718b376e`。64 张真实 Gazebo 相机图像组成量化校准集，校准包保留在本次工具目录；更换相机或场景后应重新评估校准数据。

```bash
python scripts/ax650/export_model.py /path/to/export /path/to/sim-calibration.tar
pulsar2 build --input /path/to/export/yolov8_ax650_split.onnx \
  --config /path/to/export/pulsar2.json --output_dir /path/to/compiled
```

导出保留网络结构和反量化后的训练权重，去除原激活 fake-quant 的 Q/DQ 对，再做 MSE 校准。框坐标、颜色分数和角点拆成 4、2、8 通道三个输出，避免坐标与概率共用输出量化尺度而使分数归零。角点解码的三个算子采用 S16。C++ 将三个 FP32 输出按原来的 14×6300 格式合并，继续使用原后处理。检测阈值 0.7、数字分类阈值 0.8 均未降低。

这属于重新量化的移植，不代表与原 IR 数值等价。少量仿真图像对比不能替代标注数据集上的精度评估。

板端可用以下命令检查独立图像的实际 NPU 输出和原数字分类结果：

```bash
./build/ax650_model_probe assets/yolov8_ax650.axmodel image.jpg logits.bin config/ax650_sim.toml
```

## 数字分类 NPU 后端

默认 `config/ax650_sim.toml` 与显式的 `config/ax650_sim_npu.toml` 使用 `assets/tiny_resnet_ax650.axmodel`；`config/ax650_sim_cpu.toml` 保留原 CPU 模型。分类器根据配置文件的 `.axmodel` / `.onnx` 后缀选择后端。NPU 输入为原来裁剪、灰度化、等比缩放并在左上角补零的 32×32 图像，输出为 9 个 FP32 logits，softmax 与 0.8 门限保持原实现。

分类模型复现：

```bash
python scripts/ax650/export_classifier.py /path/to/classifier /path/to/real-gazebo-jpegs
pulsar2 build --input /path/to/classifier/tiny_resnet_static.onnx \
  --config /path/to/classifier/pulsar2.json --output_dir /path/to/classifier/compiled
```

导出工具使用原 YOLO IR 定位校准图像中的装甲，再按原裁剪与缩放方式生成数字输入。已使用 64 张真实 Gazebo 帧得到的 74 个裁剪做 MSE 校准，另用 6 个独立裁剪对照原 CPU 分类器；80/80 的类别与门限判断一致，NPU 分类调用约 0.17 ms。这些图像来自当前 3 号装甲场景，尚未覆盖完整 9 类数据集。模型、校准包和源权重哈希见 `scripts/ax650/model/classifier/provenance.json`。

板端可执行 `ax650_classifier_probe MODEL ORIGINAL_ONNX PNG_DIRECTORY` 生成逐图对照结果。配置切换前，应先完成该对照和实时链路验证。恢复 CPU 后端可把 `config/ax650_sim_cpu.toml` 作为运行参数，或复制为当前 `config/ax650_sim.toml` 后重启服务。

## 时钟、几何与性能口径

`ax650_sim` 使用采集、MultiThreadYOLO、跟踪、独立规划和 UART 线程。检测队列有界，过载时保留较新的帧。规划按原来的 10 ms **仿真时间**间隔推进，超期不补算旧周期；其墙钟频率受仿真实时因子和求解时间影响。程序使用 UART 实际反馈的云台姿态，按 Gazebo 相机、枪口安装位置计算变换。仿真时间回退时丢弃旧会话结果，重建跟踪器和规划器。

正对静止的 3 号装甲可能无法凭单帧可靠区分大小，原尺寸门限会拒绝初始化。可让目标旋转后由真实角点建立类型先验，再测试静止状态；不能据场景真值强制指定大小。本次正式静止采样在旋转初始化之后进行。

状态中的 `npu_ms` 只统计 `AX_ENGINE_RunSync`，`Detect` 包括前处理、NPU、后处理和数字分类；`Classifier` 是其中分类调用的子项，不能再与 Detect 相加；`ClassifierNpu` 单独统计本帧所有分类 NPU 调用的 RunSync 时间。`Predict` 是跟踪处理，`Planner` 是最近一次独立规划周期。`Sensor` 是接收循环到本帧解码结束的时间，包含本轮等待，不能当作纯 JPEG 解码耗时。

`processed` 是完成跟踪处理的帧数，`npu_calls` 是检测网络实际 NPU 调用累计数，`classifier_npu_total` 是分类网络累计数，`total_npu_calls` 是两者之和。两者在队列丢帧时可能不同。Web 预览、Gazebo 相机、USB 发送和板端处理帧率也应分别读取。CPU 报告须标明分母：100% 单核占用与按 8 核板卡/电脑全部逻辑核归一后的百分比不同。

性能优化将 RGB 转换直接写入缓存 NPU 输入，调用 `AX_SYS_MflushCache` 后再提交推理；状态中的 `NpuInput`、`NpuOutput` 分别计时输入准备和输出同步/合并。后处理直接按原通道布局读取，保留原分数门限、有限值检查和 NMS。相机畸变系数全部为零时，用同一针孔投影公式替代迭代内部的 Rodrigues 往返转换；非零畸变继续走 OpenCV。新增投影对照测试覆盖 1080 组姿态、尺寸和畸变设置。板端对照中，6 张独立图像的检测网络输出与优化前逐元素一致。

板端诊断目标 `ax650_pipeline_bench CONFIG ITERATIONS IMAGE...` 在同一组真实图像上比较 OpenCV 1/2/4/8 线程，分别输出检测、输入、NPU、输出和分类耗时。它重复使用图像，仅用于分解开销，不是新鲜视频帧率。实际仿真入口可通过 `AX650_CV_THREADS=1..8` 设置 OpenCV 线程数。`select_sim.sh tgu` 默认选用实测的 2 线程；直接运行可执行文件且不设置环境变量时为 8。

USB 接收中断且 UART 反馈仍新鲜时，程序会尝试重新绑定本适配的 `2222:1111` 视频 gadget，状态记录 `usb_reconnects`。电脑端桥会在设备拔插时释放旧描述符并重新打开。重新插接后可用连续增长的计数验证恢复，旧页面缓存值不能视为在线测量。


## 2026-11-22 丢锁排查与分数量化修正

当前版本把三个尺度的颜色分数 logits 单独 reshape、concat 后送入 sigmoid，使其不再与 DFL 框回归分布共享量化尺度。权重、浮点网络数学运算、检测门限 0.7、数字分类门限 0.8、尺寸判断和跟踪关联门限都保持原值。新增节点的 S16 配置及模型哈希见 `scripts/ax650/model/isolated-scores-provenance.json`。

使用 120 张校准图时，可在原导出命令追加 `--isolate-scores --calibration-size 120`，然后让 Pulsar2 编译产物目录下的 `yolov8_isolated_scores.onnx`，配置使用该目录生成的 `pulsar2.json`。原始导出默认路径保留。对 12 张图比较拆分前后的浮点 ONNX，三个输出最大差值都是 0；编译量化后的 NPU 输出仍然有量化误差。

为了避免相机 JPEG 重编码及 OpenVINO 自动 BF16 混入精度比较，诊断时设置 `AX650_CAPTURE_DIRECTORY=绝对目录` 保存实际发送给板端的 JPEG（最多 360 张、间隔至少 50 ms），记录帧号、仿真时间戳和云台反馈；`AX650_PROFILE_PATH` 可保存对应返回。正常运行不设置这两个变量。原 IR 参考必须显式指定 `INFERENCE_PRECISION_HINT=f32`，与原项目 `model_runtime.hpp` 的行为一致。

`ax650_model_dataset_probe` 在板端对同一批图片保存实际 NPU 输出；`armor_logits_replay CPU_CONFIG MANIFEST IMAGE_DIR LOGITS_DIR` 则通过生产 YOLO 后处理、原 CPU 分类器及跟踪器进行离线对照。manifest 每行是文件名、仿真纳秒时间戳、实际 yaw、pitch，离线图片需要匹配时间戳，不能将不同采集轮次的同名图片混用。离线回放的采样率低于实时处理率，其帧数不能替代实时锁定率。

在完全相同的 360 张独立 JPEG、输入时钟和反馈上，原 FP32 / 旧 NPU / 新 NPU 的 tracking 帧数为 248 / 249 / 318，几何拒绝为 48 / 55 / 2。单次自旋/直线实时对照仍超过 100 FPS；直线 tracking 采样比例由 54.1% 提至 68.0%，自旋约 83% 基本相当。这只是当前仿真样本的改进，不等于所有环境的准确率结论。短暂漏检和部分姿态/尺寸歧义仍存在。

返回状态新增 `tracking_diagnostics`：`no_detection` 表示当前帧没有可用检测，`geometry_rejected` 表示有框但位姿/尺寸证据不足，`association_rejected` 表示解算后未通过原空间关联，`innovation_gate` / `filter_diverged` 表示滤波器拒绝或重建。Web 在无下一击目标时显示对应原因；它不改变控制或跟踪决策。

恢复旧检测模型可使用 `config/ax650_sim_legacy.toml`。板端保留的 `config/ax650_sim_before_accuracy_test.toml` 也可用于恢复旧模型。性能与精度对照报告在电脑仿真目录 `output/accuracy-20261122/REPORT.md`。
