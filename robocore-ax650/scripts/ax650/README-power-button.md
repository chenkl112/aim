# AX650 PWR_INT1 按键

原理图中的 `GPIO3_A25/PWR_INT1` 对应 Linux GPIO121（gpiochip3 line 25）。
SW2 空闲高电平，按下接地为低电平。监听程序检测高到低并做 120 ms 去抖，
然后执行 `systemctl poweroff`。启动时若按键已经为低电平，只等待释放，不会误关机。

这个按键是软件关机请求，不是直接切断电源；再次开机是否由该按键唤醒取决于板级 PMIC。

测试：

```bash
AX650_POWER_DRY_RUN=1 /usr/local/sbin/ax650-power-button
journalctl -u ax650-power-button
```
