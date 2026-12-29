本轮20组数据已全部保存，采集曝光均为50 ms。运行配置曝光和相机曝光读回均已恢复5000 μs。

参考源码为 chenkl112/sp_vision_25，提交604e11943b7dc3a8b466cce6d72079e5d271b2b7。

| 方法 | 留出旋转RMS | 留出位置RMS | 验证 |
|---|---:|---:|---|
| 原版IPPE + Tsai，原图坐标 | 4.9260° | 39.493 mm | 未通过 |
| 倒装坐标正规化，IPPE + LM精化 + Tsai | 0.5462° | 6.097 mm | 数值验证通过 |

精化版是对SP25流程的显式扩展，保持20/20样本、原点序与1°/30 mm验证门限。第1、6、11、16张为留出姿态。原始图像为1440×1080，求解前180°换算同时修改像素、主点及切向畸变，最终另输出原图与运行时180°图像的候选参数。

原始求解结果采用采集配置中的单位阵，因此原始R/t位于IMU坐标约定中。按用户确认，将运行参数换算为前-左-上（FLU）：t_camera2gimbal = [0.186604085973512, 0.08629265122660154, 0.014145835656529309] m。同步部署 R_gimbal2imubody、R_imuabs2world，以及倒装图像对应的主点和切向畸变；正式配置已保存，自瞄服务已运行。轴向映射由安装方向推定，独立机械对准仍未验证。

机械测量确认pitch轴相对yaw轴前移4.68 mm。以后移后的yaw参考平面为基准，相机尾部在前方118.48 mm，光轴左移77.64 mm，上移9 mm。若尾部到镜头光心向前距离为d，则光心平移是[118.48+d,77.64,9] mm；以真实pitch轴为原点则为[113.80+d,77.64,9] mm。d未知，未用0或相机外壳长度替代。两轴存在偏置，原版全t_gimbal2world=0的共同转动中心是假设，最终应用还需核对坐标和机构。

复算命令（AX650工程目录）

```bash
PYTHONPATH=/root/Projects/aim/handeye-runtime/usr/lib/python3/dist-packages \
python3 scripts/calibration/sp25_solve.py \
  calibration/handeye-sp25-manual-20261130_190913-27558 \
  --image-rotation 180 --refine-pnp
```

运行部署已使用 cmake --build build -j4 完成编译，calibration_validation、config_tests、pose_validation、projection_equivalence 检查通过。采用 R_gimbal2world = R_imuabs2world × Q × R_gimbal2imubody，在20组反馈姿态上最大yaw差0.116067°、pitch差0.0007043°。配置快照与校验值见 ax650_rm27.deployed-flu.toml 和 runtime_deployment.json。

20:28重启采集服务，恢复USB重枚举后卡住的相机句柄。20:29:02–20:29:32连续采样，NPU任务计数860→1999，Web占用9–10%，相机使用当前 /dev/bus/usb/002/004。另启用 ax650-npu-statistics.timer，在驱动出现后自动打开统计，避免重启时节点尚未创建导致Web无NPU读数。这是短时恢复验证，不代表USB掉线根因已消除。
