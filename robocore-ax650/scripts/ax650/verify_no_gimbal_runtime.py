#!/usr/bin/env python3
"""用实拍视频验证正式入口运行完整线程且不打开云台设备，不需要下位机。"""
import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time


def setting(config, section, key, value):
    pattern = rf"(\[{re.escape(section)}\]\n)(.*?)(?=\n\[|\Z)"
    match = re.search(pattern, config, re.S)
    if not match:
        raise ValueError(f"Missing section {section}")
    body, count = re.subn(rf"(?m)^{re.escape(key)}\s*=.*$", f"{key} = {value}", match[2])
    if count != 1:
        raise ValueError(f"Missing or repeated {section}.{key}")
    return config[:match.start()] + match[1] + body + config[match.end():]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/auto_aim_sentry"))
    args = parser.parse_args()
    binary = args.binary.resolve()
    env = dict(os.environ, AX650_DISPLAY="0", AX650_PROFILE="1", AX650_CV_THREADS="2")
    env.pop("AX650_VISION_ALWAYS", None)
    with tempfile.TemporaryDirectory(prefix="aim-no-gimbal-") as directory:
        root = Path(directory)
        config = args.config.read_text()
        config = setting(config, "camera", "source", '"' + str(args.video.resolve()) + '"')
        # 此路径故意不存在：若无下位机模式仍构造 Gimbal，启动必须失败。
        nonexistent_port = root / "serial-must-not-open"
        config = setting(config, "gimbal", "com_port", '"' + str(nonexistent_port) + '"')
        config_path = root / "config.toml"
        config_path.write_text(config)
        invalid = subprocess.run(
            [binary, config_path, "--no-gimbal=true", "--fixed-qw=0"],
            env=env, capture_output=True, text=True, timeout=10)
        assert invalid.returncode != 0, invalid.stdout + invalid.stderr
        assert "finite and nonzero" in invalid.stdout + invalid.stderr
        normal = subprocess.run([binary, config_path], env=env, capture_output=True,
                                text=True, timeout=10)
        assert normal.returncode != 0, normal.stdout + normal.stderr
        assert "failed to open gimbal serial" in normal.stdout + normal.stderr
        with (root / "runtime.log").open("w+") as log:
            process = subprocess.Popen(
                [binary, config_path, "--no-gimbal=true", "--fixed-qw=0", "--fixed-qx=1"],
                env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 18
                while time.monotonic() < deadline:
                    assert process.poll() is None, "Full runtime exited unexpectedly"
                    for descriptor in Path(f"/proc/{process.pid}/fd").iterdir():
                        try:
                            target = os.readlink(descriptor)
                        except FileNotFoundError:
                            continue
                        assert not target.startswith("/dev/tty"), target
                        assert target != str(nonexistent_port), target
                    log.seek(0)
                    output = log.read()
                    if ("Tracking stats" in output and "Planning profile" in output and "Control profile" in output
                            and "Detector profile" in output):
                        break
                    time.sleep(.2)
                else:
                    raise AssertionError("Missing pipeline diagnostics:\n" + output)
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                    raise AssertionError("Full runtime did not shut down promptly")
            log.seek(0)
            output = log.read()
        print(output, end="")
        assert process.returncode == 0, output
        assert "UART disabled" in output, output
        assert re.search(r"Tracking stats .*detections=[1-9]", output), output
        assert re.search(r"classifier_calls=[1-9]", output), output
        assert re.search(r"Planning profile .*planner_calls=[1-9]", output), output
        assert not re.search(r"Control profile .*send_calls=[1-9]", output), output
        assert "uart_enabled=false" in output, output
        print("PASS: full runtime, digit classification, tracking and planner calls, zero UART; "
              "normal serial mode and invalid quaternion checks passed")


if __name__ == "__main__":
    main()
