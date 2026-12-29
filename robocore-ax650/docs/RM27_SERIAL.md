# AX650 与 RM27_Infantry 串口接入

自瞄来源：[TGU_Robocore_2027 auto-aim-v0.1](https://github.com/chenkl112/TGU_Robocore_2027/tree/auto-aim-v0.1)，
核对分支提交 `e4b287fe4169b46f07a36399d2d2033df5658d0b`。
保留板上 AX650 推理适配与自瞄算法，只替换设备通信/运行入口。

正式工程：`/root/Projects/aim/robocore-ax650`。
旧代码备份：`/root/Projects/aim/robocore-before-rm27-20261128.tar.gz`。

仿真的 UART、USB 视频/标定注入和仿真时钟入口已移除。正式链路复用
`auto_aim_sentry`：本机相机 → AX650 检测 → 四元数姿态插值 → 跟踪/MPC → 串口。

```bash
bash scripts/ax650/build_board.sh
bash scripts/ax650/run_hardware.sh
# 或指定自己的标定配置
bash scripts/ax650/run_hardware.sh config/ax650_rm27.toml
```

配置使用 `/dev/ttyS4`、1000000 baud、8N1、无流控，对端为固件 UART10。
接线和电平按各板硬件手册确认，TX/RX 交叉且共地。
`[camera]` 使用实际摄像头及标定参数；当前文件保留原实机配置的标定模板，
不能替代本套相机/云台的标定。NPU 模型沿用板上已有的
`assets/yolov8_ax650_isolated_scores.axmodel`，数字分类继续使用
`assets/tiny_resnet_ax650.axmodel`。

## 当前固件的线上布局

依据 `TGURM304/RM27_Infantry` 提交
`995ae3ff7e4ab6878657b769a0b0e789e44dbbe5` 的
`app/task/vision/vision.h`、`vision.cc` 和 `gimbal/gimbal_task.cc`。
所有浮点数是小端 IEEE754 float32。协议没有 `SP` 或 `AXS1` 帧头。

| 方向 | 长度 | 字段（按线上顺序） |
| --- | --- | --- |
| 下位机 → 上位机 | 35 字节 | mode:u8, q[wxyz]:4f, yaw:f, yaw_vel:f, pitch:f, pitch_vel:f, crc16:u16 |
| 上位机 → 下位机 | 27 字节 | mode:u8, yaw_delta:f, yaw_vel:f, yaw_acc:f, pitch_delta:f, pitch_vel:f, pitch_acc:f, crc16:u16 |

反馈 CRC16 使用反射多项式 0x8408、初值 0xffff，无最终异或，
计算前 33 字节，末尾 2 字节为小端 CRC。上位机逐字节滑动校验，
支持分片、连续多包与噪声重同步；同时验证 mode、有限浮点数与四元数范数。
控制帧对前 25 字节使用同一 CRC16 算法，末尾附加 2 字节小端 CRC。

反馈 mode：0 空闲、1 自瞄、2 小符、3 大符。仅新鲜的 mode=1 允许自瞄输出。
控制 mode：0 停控、1 控制但不开火、2 控制且开火。
最新固件发送 yaw/pitch 为 rad，yaw_vel/pitch_vel 为 rad/s。
上位机直接使用反馈值；控制增量为 rad，速度为 rad/s，加速度为 rad/s²。固件将 yaw_delta/pitch_delta 从内部目标角度中减去。
上位机把规划器 MPC 输出的 `yaw_vel`/`yaw_acc`/`pitch_vel`/`pitch_acc` 作为前馈一并下发，
停控、保持或指令过期时这四个字段清零；当前固件尚未消费它们（见下文联调限制）。
四元数按固件 wxyz 使用，轴向仍需实机核对。

协议没有弹速和敌方颜色：`gimbal.bullet_speed` 填实测 m/s，
`tracker.enemy_color` 按赛场设置。当前按用户要求先配置为 20 m/s，仍需实测复核；设为 0 时规划器停控。
`planner.auto_fire` 保持 false，完成标定与实机联调后再决定开启。

失联超过 `gimbal.feedback_timeout_ms` 后输出停控；恢复反馈、模式切换、
串口重连都会使旧跟踪会话/旧指令失效。命令过期及非有限数据也会停控。
接收时间使用本机 steady_clock；固件无时间戳，未校正 UART 传输/排队延迟。

## 当前固件的联调限制

最新提交已接收目标角度并实现自瞄角度控制。本次上位机适配不改动或刷写固件。
以下行为仍需在下位机完善，否则上位机的停控/超时策略不能保证下位机停止运动：

1. `vision_callback()` 只复制首个完整结构体，尚未校验收到的 CRC16、mode 或有限浮点数，
   也没有处理分片、粘包和重同步。无帧头协议需两端约定可靠的帧边界策略。
2. `GIMBAL_AUTO_AIM` 分支直接读取目标角度，尚未检查命令 mode 和接收超时。
   因此上位机发 mode=0 并不意味着当前固件已执行停控。
3. `vision::send(1, ...)` 固定上报自瞄模式，尚未反映遥控器禁用/其他云台模式。
4. 接收缓冲区在 UART 回调和控制任务之间共享，尚无一致性快照保护。
   自瞄分支目前仅消费 yaw_target/pitch_target，速度、加速度及开火位仍未接入。

## 旧版本迁移

此版本只对接 `995ae3f` 协议：反馈 35 字节、控制 27 字节、角度统一弧度。
旧版 `8499ecd` 的 25 字节无 CRC 控制包及以度发送的 yaw 反馈不再兼容，
上下位机必须同时使用相匹配的版本。

## 验证

在板上运行实际 Release 编译和现有测试；`gimbal.rm27_protocol` 用独立的
固件格式字节向量验证反馈 CRC、噪声/坏包恢复、分片/多包、弧度反馈及精确 27 字节控制与 CRC16。
现有生命周期测试覆盖静默启动、反馈超时、模式切换、重连、位姿历史和发送背压撤销。
实机联调还需确认相机、有效反馈、坐标轴方向、标定和弹速。

2026-11-28 板端验证结果：

- 完整 Release 构建通过，`ldd -r build/auto_aim_sentry` 无缺失库或未解析符号。
- 31 项串口/云台测试与 1 项配置回归均通过。
- 正式程序用伪终端反馈及故意缺失的相机启动，成功加载 AX650 模型，
  发出 12 个校验通过的 27 字节停控包；SIGTERM 后约 0.55 秒退出。
  该测试验证初始化/通信/退出，未验证相机图像推理或运动目标跟踪。
- `/dev/ttyS4` 以 1 Mbps 只读采样 3 秒，收到 0 字节；板上未发现 `/dev/video*`。
  没有进行物理云台控制、实拍闭环或开火验证。

构建和测试日志保存在 `/root/Projects/aim/rm27-*-20261128.log`；
只读串口结果保存在 `/root/Projects/aim/rm27-passive-995ae3f.json`。
