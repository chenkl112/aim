# 红色装甲高帧率录制

脚本已部署到 `root@192.168.1.10`。默认读取 `robocore-ax650.service` 的有效 ExecStart，包括 systemd 覆盖配置。当前对应 `config/ax650_vision.toml`：相机 `mvs://DA3694213`，1440×1080、曝光 2000 μs、固定硬件增益 16.98 dB。录制不会修改自瞄配置；可用 `--config` 显式指定另一份配置。

```bash
ssh root@192.168.1.10
cd /root/Projects/aim/robocore-ax650
bash scripts/ax650/record_armor.sh --seconds 10 --fps 120
```

默认在 AX650 接的屏幕全屏预览；采集请求 120 FPS，屏幕最多刷新 15 FPS。预览默认仅对显示画布增亮 8 倍，标题标明 `VIEW x8`，便于短曝光时构图；AVI 和 PNG 始终保存原始亮度。`--preview-gain 1` 可看原始亮度，支持 0～32 范围内的正数。预览与采集分别运行，屏幕绘制不会阻塞相机读帧。实际帧率、相机丢帧由帧号和主机时间戳统计，见终端 `CAPTURE` 与输出的 `session.json`、`frames.csv`。

## 为什么先缓冲再编码

板上当前 JPEG 编码约 57 ms/帧，同步边采边存只能约 14 FPS。默认 `--mode buffered`：先把原始 BayerRG8 图像存进有上限的内存缓冲，采集结束后生成 MJPG AVI。每个采集帧都有独立数据副本，预览显示旋转后的彩色画面；保存的视频也旋转 180°，无叠字。

默认录制 10 秒、120 FPS，预留缓冲约 1.94 GiB；开始前检查可用内存，并额外保留 768 MiB。内存不足会在打开相机之前报错。缓冲模式不能无限录制，延长时长必须通过内存检查。

`CAPTURE DONE` 表示采集结束，之后仍要编码保存，可能需要一分钟以上。**等到最后的 `SAVED` 且命令返回，再关闭 SSH。** Ctrl+C 或屏幕 Q / Esc 会结束采集并保存已采内容；保存期间再中断可能只保留部分视频。内存缓冲期间断电或强杀进程会丢失尚未编码的内容。

3 秒实机预览试录已达到 119.92 FPS，保存 360 帧，相机帧号连续。最终 10 秒验证结果记录在项目根目录的 `RECORDER-20261214.md`。

## 屏幕与服务

无需 SSH 图形转发，默认使用本地 `DISPLAY=:0`，优先读取 `/var/run/lxdm/lxdm-:0.auth`。通过 `ARMOR_DISPLAY`、`XAUTHORITY` 可指定桌面。显示检查失败会报错，不会静默取消预览；明确需要无屏时加 `--no-display`。

用户要求停止的自瞄服务保持停止。录制脚本只使用相机，不打开控制串口。包装脚本仅在启动前服务正在运行时临时停止并在结束后恢复；原先停止则不会启动。相机不能同时被另一个程序占用。

## 输出

终端 `RECORD_DIR=...` 给出目录，默认为 `records/red-年月日-时分秒-*`。

- `video-000.avi` 等：每 10 秒分段的 MJPG，完整保存缓冲中的所有帧，名义帧率与请求相同。
- `frames.csv`：视频段、段内帧号、真实主机单调时间、相机帧号、设备时间戳 tick 与相机帧号缺口。
- `snapshots/*.png`：约每秒一张无损彩色图，与视频来自相同采集数据。
- `source.toml`：完整实机配置快照；`session.json` 包含 `capture.actual_capture_fps`、采集帧数、实际保存帧率、相机读回值、丢帧和结束原因。

时间戳是 SDK 读帧后的主机时间，不是硬件曝光时刻。配置 `camera.fps=0` 表示自瞄不限速；缓冲录制独立请求 `--fps 120`，实际请求与读回值保存在元数据中。配置存在 `camera.gain_db` 时，录制关闭自动增益并设置相同固定增益，回读验证；没有该字段时才使用连续自动增益。曝光、增益和自动模式均写入 `camera_readback`。

编码后的 AVI 是固定帧率视频，实际时序仍以 CSV 为准。若相机丢帧，名义 120 FPS 不能代表实际采集达到 120。录制不采集 IMU，不能作为完整跟踪回放数据。

## 其他用法

```bash
# 默认就是 10 秒、120 FPS，带本机预览
bash scripts/ax650/record_armor.sh

# 检查依赖、显示、配置与内存，不停止服务或打开相机
bash scripts/ax650/record_armor.sh --check

# 传统边采边存模式：适合较长录制，实际速度受板端编码限制
bash scripts/ax650/record_armor.sh --mode stream --seconds 60 --fps 30

# 持续低帧率录制，Ctrl+C 结束
bash scripts/ax650/record_armor.sh --mode stream --seconds 0 --fps 30
```

Windows 一条命令启动：

```powershell
ssh -t root@192.168.1.10 "cd /root/Projects/aim/robocore-ax650 && bash scripts/ax650/record_armor.sh --seconds 10 --fps 120"
```

拉回整个输出目录：

```powershell
scp -r root@192.168.1.10:/root/Projects/aim/robocore-ax650/records/red-实际目录名 .
```

重新部署用根目录的 `upload-recorder.ps1`，上传四个录制脚本并检查。Python/OpenCV 来自板上现有 `handeye-runtime`，MVS SDK 在 `/opt/MVS`；剩余磁盘低于 1 GiB 会保存已写内容并退出。

开发验证：Linux 的现有 Python/OpenCV 环境下运行 `python3 -m unittest discover -s tests -p 'test_record*.py' -v`。覆盖实际 MJPG/FFV1 编解码、帧号/时间戳对应、原始缓冲所有权、主机时间抖动不误丢帧、内存不足、采集中断、相机异常、预览及服务恢复。
