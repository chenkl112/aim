# AX650 装甲板自瞄

面向 RoboMaster 联盟赛的 AX650 实机自瞄工程：**YOLOv8 检测 + 数字分类 + 尺寸判定/PnP/朝向优化 + 整车 EKF + TinyMPC 云台控制**，通过串口与 RM27_Infantry 下位机通信；配套一个实时遥测看板 `aim-web`。

- 主工程：[`robocore-ax650/`](robocore-ax650/)
- 遥测看板：[`aim-web/aim_web.py`](aim-web/aim_web.py)
- 下位机协议：[`robocore-ax650/docs/RM27_SERIAL.md`](robocore-ax650/docs/RM27_SERIAL.md)
- 自瞄模块说明：[`robocore-ax650/app/auto_aim/README.md`](robocore-ax650/app/auto_aim/README.md)

> **安全提示**：默认 `planner.auto_fire = false`。在完成标定、坐标轴方向、弹速、协议与实机闭环验证前，不要开启自动开火。

## 主流程

```text
图像（MVS 相机 / 视频）
        ↓
YOLOv8 检测 → 数字分类 → 尺寸判定 / PnP / 朝向优化
        ↓
整车 EKF 跟踪 → 弹道拦截与 TinyMPC（yaw / pitch 两轴）
        ↓
RM27 串口控制帧（27 字节） ──→ 下位机
        ↑
35 字节反馈帧（四元数、yaw/pitch 与角速度）
```

当前识别联盟赛中的英雄、工程、步兵和哨兵装甲板；前哨站、基地及非装甲目标会被过滤，能量机关不在本模块范围内。

## 仓库结构

```text
.
├── aim-web/
│   └── aim_web.py                 # 实时遥测看板（仅 Python 标准库）
├── robocore-ax650/                # 自瞄主工程（C++20）
│   ├── app/auto_aim/              # 检测、解算、跟踪、规划、流水线
│   ├── io/                        # 串口/云台、MVS/OpenCV 相机
│   ├── task/                      # 正式入口、运行时、回放与诊断程序
│   ├── tools/                     # CRC、Logger、数学、Foxglove、toml++
│   ├── scripts/ax650/             # 板端构建、部署、运行、录包、预览
│   ├── scripts/calibration/       # 手眼标定采集与求解脚本
│   ├── config/                    # ax650_rm27.toml 等配置
│   ├── assets/                    # AX650/ONNX 模型与 XML/BIN
│   ├── calibration/               # 手眼标定记录与结果
│   ├── docs/                      # 协议、审查、精度与发布记录
│   ├── tests/                     # 算法、基础设施、io 回归
│   ├── cmake/                     # 生产库与测试共用的 CMake 目标
│   ├── LICENSES/                  # 第三方许可与模型来源说明
│   └── 项目结构与代码风格.md      # 目录职责与代码风格约定
├── .gitignore
└── README.md
```

`build/`、日志、`records/` 录包、`accuracy-exact-*/`、`eval-current/`、`heldout/`、`classifier-validation/` 等大体积实验数据不入库；`robocore-ax650/calibration/` 按当前约定保留。

## 快速开始（板端，AX650）

板端默认目录为 `/root/Projects/aim`，工具链与运行库位于 `/root/Projects/aim/robocore-toolchain`、`/root/Projects/aim/robocore-runtime`（可用 `AX650_TOOLCHAIN` / `AX650_RUNTIME` 覆盖）。

```bash
cd /root/Projects/aim/robocore-ax650
bash scripts/ax650/build_board.sh        # 交叉构建 build/auto_aim_sentry
bash scripts/ax650/run_hardware.sh       # 默认读取 config/ax650_rm27.toml
# 或指定配置
bash scripts/ax650/run_hardware.sh config/ax650_rm27.toml
```

从开发机把当前源码部署到板端并构建：

```bash
python3 scripts/ax650/deploy.py root@<板卡地址> --identity ~/.ssh/<密钥>
```

板端依赖：AXERA SDK（`/soc/include`、`/soc/lib`）、AXCL 运行库、OpenCV、Eigen3、Boost 头文件，以及支持 C++20 `std::format` 的编译器（由 `robocore-toolchain` 提供）；使用 `mvs://` 相机时还需要海康 MVS SDK（`/opt/MVS`，CMake 会自动探测 `MvCameraControl`）。构建结束会执行 `ldd -r build/auto_aim_sentry` 检查缺失库/未解析符号。

## 配置要点

当前实车配置为 [`robocore-ax650/config/ax650_rm27.toml`](robocore-ax650/config/ax650_rm27.toml)：

| 配置 | 当前值 | 说明 |
|---|---|---|
| `camera.source` | `mvs://DA3694213` | 海康 MVS 相机序列号；也支持设备路径、视频文件或流地址 |
| `camera.width` / `height` | `1440` / `1080` | 采集分辨率 |
| `camera.fps` / `exposure_us` | `200.0` / `3000.0` | 帧率上限与曝光时间 |
| `yolo.yolo_model` | `assets/yolov8_ax650_isolated_scores.axmodel` | AX650 检测模型 |
| `classifier.classify_model` | `assets/tiny_resnet_ax650.axmodel` | 数字分类模型 |
| `tracker.enemy_color` | `red` | 敌方装甲颜色 |
| `gimbal.com_port` / `baudrate` | `/dev/ttyS4` / `2000000` | RM27 下位机串口，8N1、无流控 |
| `gimbal.bullet_speed` | `20.0` | 协议不带弹速，填实测值；为 0 时规划器停控 |
| `gimbal.feedback_timeout_ms` | `100` | 反馈静默超时后停控 |
| `planner.max_target_age` | `0.1` | 最后有效观测的最长使用时间（秒） |
| `planner.auto_fire` | `false` | 标定、协议、实机闭环验证前保持关闭 |

相机内参、畸变、`R_camera2gimbal` / `t_camera2gimbal` 必须对应当前机械安装；换相机、镜头或云台后需重新标定。资源路径规则、完整字段说明与角度/时间单位见 [`robocore-ax650/README.md`](robocore-ax650/README.md) 和 [`app/auto_aim/README.md`](robocore-ax650/app/auto_aim/README.md)。

## 下位机协议（RM27_Infantry）

当前对接 `TGURM304/RM27_Infantry` 提交 `995ae3f`，完整说明见 [`docs/RM27_SERIAL.md`](robocore-ax650/docs/RM27_SERIAL.md)：

- 下位机 → 上位机：**35 字节** — `mode:u8, q[wxyz]:4f, yaw:f, yaw_vel:f, pitch:f, pitch_vel:f, crc16:u16`
- 上位机 → 下位机：**27 字节** — `mode:u8, yaw:f, yaw_vel:f, yaw_acc:f, pitch:f, pitch_vel:f, pitch_acc:f, crc16:u16`
- 小端 IEEE754，无帧头；CRC16 反射多项式 `0x8408`、初值 `0xffff`，计算前 33 / 25 字节，末尾 2 字节小端 CRC
- 反馈 `mode`：0 空闲、1 自瞄、2 小符、3 大符；控制 `mode`：0 停控、1 控制不开火、2 控制且开火
- 单位：角度 rad、角速度 rad/s、角加速度 rad/s²

实现位于 `io/command.hpp`（线上结构体）、`io/gimbal/gimbal.cpp`（收发与发送边界复核）和 `io/serial/`（滑窗解析）；回归在 `tests/io/gimbal_lifecycle_tests.cpp` 的 `rm27_protocol` 场景。

**已知限制**：当前固件侧 `vision_callback()` 尚未校验 CRC、分片/粘包与重同步，`GIMBAL_AUTO_AIM` 分支未检查 mode 与接收超时，速度/加速度与开火位也尚未接入；上位机的停控/超时策略不能替代下位机自身的禁射与超时停控。开启自动开火前需先完成固件修复与实机验证。

## 遥测看板 aim-web

`aim-web/aim_web.py` 仅依赖 Python 标准库，实时 tail `AX650_AIM_TRACE` 输出的 CSV，并在浏览器中显示曲线：

```bash
python3 aim-web/aim_web.py --file /root/Projects/aim/aim-trace-latest.csv --host 0.0.0.0 --port 8765
```

程序端开启 trace：

```bash
AX650_AIM_TRACE=/root/Projects/aim/aim-trace-latest.csv bash scripts/ax650/run_hardware.sh
```

该 CSV 每帧记录规划结果与反馈：`time_ms, control, reason, target_yaw_deg, target_pitch_deg, cmd_yaw_deg, cmd_pitch_deg, fb_yaw_deg, fb_pitch_deg, dev_yaw_deg, dev_pitch_deg, cmd_dev_yaw_deg, cmd_dev_pitch_deg`。

串口原始 trace 由 `AX650_TRACE` 环境变量开启，记录收发 `mode / yaw / yaw_vel / yaw_acc / pitch / pitch_vel / pitch_acc / crc / feedback_yaw / feedback_pitch`，用于核对 27 字节控制帧与 35 字节反馈。

## 模型与标定

- 检测模型：`assets/yolov8_ax650_isolated_scores.axmodel`（AX650 当前使用）；其余 `.axmodel`、OpenVINO `yolov8_640x480.xml/.bin` 与 `yolov8_416x416.*` 为历史/对照版本。
- 数字分类：`assets/tiny_resnet_ax650.axmodel`；CPU/OpenVINO 路径使用 `assets/tiny_resnet.onnx`。
- 模型来源与哈希记录见 `robocore-ax650/scripts/ax650/model/provenance.json` 及 `docs/` 下的精度记录。
- 手眼标定记录与结果保存在 `robocore-ax650/calibration/`，采集/求解脚本在 `robocore-ax650/scripts/calibration/`。标定数据只对应当时那套相机/云台安装，不能替代本队实车标定。

## 离线回放

录包由同名前缀的 `.avi` 与 `.txt`（每帧一行 `时间秒 q_w q_x q_y q_z`）组成：

```bash
./build/full/auto_aim_test --config-path=config/auto_aim.toml \
  --device=CPU --headless=true --output=replay.csv "$REPLAY_PREFIX"
```

`--start-index` / `--end-index` 可限定帧范围；省略 `--headless=true` 可显示画面。CSV 字段、原子写入与失败处理见 [`robocore-ax650/README.md`](robocore-ax650/README.md#离线回放与-csv)。

## 测试与开发

```bash
# 纯算法构建 + 全部测试（无需相机、OpenVINO、Boost）
cmake -S . -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON \
  -DROBOCORE_WITH_VISION=OFF -DROBOCORE_WITH_IO=OFF -DROBOCORE_WITH_FOXGLOVE=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenVINO=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_Boost=TRUE \
  -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=TRUE
cmake --build build/core -j4
ctest --test-dir build/core --output-on-failure -j4

# 串口/云台独立测试（伪终端，无需真实设备）
cmake -S tests/io -B build/io-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/io-debug
ctest --test-dir build/io-debug --output-on-failure
```

完整构建（Release + OpenVINO 模型回归）、ASan/UBSan、格式检查与录包脚本见：

- [`robocore-ax650/README.md`](robocore-ax650/README.md)
- [`robocore-ax650/tests/io/README.md`](robocore-ax650/tests/io/README.md)
- [`robocore-ax650/scripts/ax650/README-record-armor.md`](robocore-ax650/scripts/ax650/README-record-armor.md)

## 代码组织与风格

- `io` 不依赖 `app`，`tools` 保持通用，`app` 只依赖 `io` / `tools`，`task` 负责组装配置、设备、算法与流程，`config` 只放参数。
- 自有 C++ 以 `robocore-ax650/.clang-format` 为准，使用 `clang-format 23.1.5` 和 `tools/check_format.py` 检查。
- 接口注释使用中文，写清单位、坐标方向、状态/观测时间和线程所有权；跨线程只传不可变快照，设备锁内不做背压等待。
- 详细约定见 [`robocore-ax650/项目结构与代码风格.md`](robocore-ax650/项目结构与代码风格.md)。

## 项目来源与许可

- 主工程基于本队自有项目 `TGU_Robocore_2027` 的 `auto-aim-v0.1` 分支（核对提交 `e4b287fe4169b46f07a36399d2d2033df5658d0b`），目录职责与代码风格沿用 [`项目结构与代码风格.md`](https://github.com/chenkl112/TGU_Robocore_2027/blob/auto-aim-v0.1/%E9%A1%B9%E7%9B%AE%E7%BB%93%E6%9E%84%E4%B8%8E%E4%BB%A3%E7%A0%81%E9%A3%8E%E6%A0%BC.md)。
- AX650 适配、RM27 串口接入与实测方法参考 [Astra-Whale/SHtech_auto_aim](https://github.com/Astra-Whale/SHtech_auto_aim) 的 AX650 部署与性能测试经验。
- 自瞄实现上游为 TongjiSuperPower `sp_vision_25`，MIT 许可证保留在 [`robocore-ax650/LICENSES/sp_vision_25-MIT.txt`](robocore-ax650/LICENSES/sp_vision_25-MIT.txt)。
- 模型许可与第三方声明见 [`robocore-ax650/LICENSES/README.md`](robocore-ax650/LICENSES/README.md)：YOLO XML 元数据声明 Ultralytics AGPL-3.0，公开分发或商用前请核实模型来源与许可义务。
