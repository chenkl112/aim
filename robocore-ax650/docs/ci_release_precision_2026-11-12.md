# Release CI 中的 CPU 推理精度差异

[失败运行 43197380210](https://github.com/chenkl112/TGU_Robocore_2027/actions/runs/43197380210) 在模型和进程测试阶段失败，构建本身成功。日志里的五项失败为 `auto_aim.vision_pipeline`、`runtime.positive_target_recovery`、`runtime.pose_wait_shutdown`、`runtime.replay_deterministic`、`runtime.replay_positive_seek`；这些测试共用同一张红色英雄合成图。检测结果均为空，后续跟踪与控制因此无法建立。该运行的 `13191d1` 与上一次成功运行的 `90ffdec` 文件树相同。

原编译调用只指定 LATENCY，没有指定浮点推理精度。OpenVINO CPU 插件的默认精度随处理器能力变化。用当前固定模型和同一张 OpenCV 图像测试，FP32 的检测置信度为 `0.94101655`，BF16 为 `0.00255091`，后者低于正常检测门限。原 CI 日志没有记录 CPU 的精度属性；本地通过主动设置 BF16 默认值，复现了同样的正例消失及后续控制失败路径。

修复将模型编译策略集中在 `app/auto_aim/yolos/model_runtime.hpp`，明确指定 FP32 推理精度。检测器和直接检查模型输出的关键点测试使用同一策略。权重、正例图、检测/分类门限及原有断言均未修改；FP32 提示也不意味着承诺不同推理设备间逐位相同的输出。

新增 `auto_aim.yolo_precision` 回归将 CPU 默认值显式设为 BF16，随后调用生产编译策略，核对真实模型正例置信度高于 0.8 且编译模型使用 FP32。修复前它输出 `compiled=bf16`、置信度 `0.00255091` 并失败；修复后正例恢复。测试同时打印实际机器的原始 CPU 精度默认值，供后续检查。

本地按 CI 的 Ninja Release 配置构建，CTest **84/84** 通过，包括原来失败的五项及新增精度回归。clang-format **23.1.5** 对项目自有源码检查通过。Debug core 与 I/O 的生产代码未改动，本轮没有用局部模型测试代替原有 Release 全套断言。

## 格式闸

| 项目 | 结果 | 证据 |
|---|---|---|
| 中英文使用说明同步 | PASS | README.md、README.en.md 的“检测模型”段落说明 FP32 策略；README.zh-CN.md:3 指向统一维护的中文版 |
| 模型策略与回归可复查 | PASS | app/auto_aim/yolos/model_runtime.hpp:14；tests/auto_aim/yolo_precision_tests.cpp:19 主动设置 BF16 默认值，随后验证真实模型输出 |
| 格式与完整构建 | PASS | 固定版本 clang-format 全仓检查通过；Ninja Release 构建成功，CTest 84/84 |
| Markdown 与相对链接 | PASS | 本轮修改文档的代码块和仓内相对链接检查通过 |

## 耦合闸

| 项目 | 结果 | 证据 |
|---|---|---|
| 模型路径不绑定本机 | PASS | tests/auto_aim/yolo_precision_tests.cpp:21 使用配置加载后的模型路径；生产库沿用原设备配置 |
| 生成物不进入提交 | PASS | .gitignore:9 排除 build；新增内容只有源码和说明，没有运行日志、模型副本或虚拟环境 |
| 全仓路径与私有服务 | PASS | 全仓已跟踪文本复扫，没有未批准命中 |

## 隐私闸

| 项目 | 结果 | 证据 |
|---|---|---|
| 凭据与私钥 | PASS | 全仓文本和本地可达历史新增行复扫，没有凭据、私钥或带密码连接串 |
| 版权例外 | PASS | 仅保留 .publish-allow:11、.publish-allow:12、.publish-allow:13 中的既有第三方版权邮箱例外 |

可上传。提交信息使用 `fix: 固定模型推理精度修复Release检查`；推送后检查对应 GitHub Actions 运行结果。
