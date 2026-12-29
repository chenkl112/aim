#!/usr/bin/env python3
"""AX650 aim telemetry live dashboard.

Tails the C++ AX650_AIM_TRACE CSV and serves a self-contained real-time web UI.
Only Python standard library is required on the board.
"""
import argparse
import json
import os
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class Telemetry:
    def __init__(self, path, max_rows=60000):
        self.path = path
        self.lock = threading.Lock()
        self.rows = deque(maxlen=max_rows)
        self.epoch = 0
        self.inode = None
        self.offset = 0
        self.partial = b""
        self.reason = "unknown"
        self.control = 0
        self.last_received = None
        self.rate = 0.0
        self.service = "unknown"
        self._last_service_check = 0.0
        self._last_rate_check = 0.0
        self._stop = threading.Event()

    @staticmethod
    def parse_line(line):
        text = line.decode("utf-8", "replace").strip()
        if not text or text.startswith("time_ms"):
            return None
        parts = text.split(",")
        if len(parts) < 11:
            return None
        try:
            t = float(parts[0])
            control = 1 if int(float(parts[1])) != 0 else 0
            reason = parts[2]
            target_yaw = float(parts[3])
            target_pitch = float(parts[4])
            fb_yaw = float(parts[7])
            fb_pitch = float(parts[8])
            dev_yaw = float(parts[9])
            dev_pitch = float(parts[10])
        except (ValueError, IndexError):
            return None
        return ((t, control, target_yaw, target_pitch, fb_yaw, fb_pitch, dev_yaw, dev_pitch),
                reason, control)

    def _reset_locked(self):
        self.rows.clear()
        self.epoch += 1
        self.partial = b""
        self.reason = "unknown"
        self.control = 0
        self.last_received = None
        self.rate = 0.0

    def _check_service(self, now):
        if now - self._last_service_check < 2.0:
            return
        self._last_service_check = now
        try:
            result = subprocess.run(
                ["systemctl", "is-active", "robocore-ax650.service"],
                capture_output=True, text=True, timeout=1.0)
            self.service = result.stdout.strip() or "unknown"
        except Exception:
            self.service = "unknown"

    def run(self):
        while not self._stop.is_set():
            try:
                stat = os.stat(self.path)
                if self.inode != stat.st_ino or stat.st_size < self.offset:
                    with self.lock:
                        self._reset_locked()
                    self.inode = stat.st_ino
                    self.offset = 0
                if stat.st_size > self.offset:
                    with open(self.path, "rb") as handle:
                        handle.seek(self.offset)
                        chunk = handle.read(stat.st_size - self.offset)
                    self.offset += len(chunk)
                    data = self.partial + chunk
                    lines = data.split(b"\n")
                    self.partial = lines.pop()
                    parsed = []
                    last_reason = None
                    last_control = None
                    for line in lines:
                        item = self.parse_line(line)
                        if item is None:
                            continue
                        row, reason, control = item
                        parsed.append(row)
                        last_reason = reason
                        last_control = control
                    if parsed:
                        now = time.time()
                        with self.lock:
                            self.rows.extend(parsed)
                            self.reason = last_reason
                            self.control = last_control
                            self.last_received = now
                            if now - self._last_rate_check > 0.25:
                                self._last_rate_check = now
                                count = 0
                                end_t = parsed[-1][0]
                                first_t = end_t
                                for row in reversed(self.rows):
                                    if row[0] < end_t - 2000.0:
                                        break
                                    count += 1
                                    first_t = row[0]
                                if count > 1 and end_t > first_t:
                                    self.rate = (count - 1) / ((end_t - first_t) / 1000.0)
            except FileNotFoundError:
                if self.inode is not None:
                    with self.lock:
                        self._reset_locked()
                    self.inode = None
                    self.offset = 0
            except Exception:
                pass
            self._check_service(time.time())
            self._stop.wait(0.05)

    @staticmethod
    def _window(rows, window_s):
        if not rows:
            return []
        cutoff = rows[-1][0] - window_s * 1000.0
        lo, hi = 0, len(rows)
        while lo < hi:
            mid = (lo + hi) // 2
            if rows[mid][0] < cutoff:
                lo = mid + 1
            else:
                hi = mid
        return rows[lo:]

    def snapshot(self, window, after=None, epoch=None):
        with self.lock:
            rows = list(self.rows)
            current_epoch = self.epoch
            reason = self.reason
            control = self.control
            last_received = self.last_received
            rate = self.rate
            service = self.service
        now = time.time()
        reset = True
        if after is not None and epoch is not None and epoch == current_epoch:
            if not rows:
                out, reset = [], False
            elif after < rows[0][0] - 1e-6:
                out, reset = self._window(rows, window), True
            else:
                lo, hi = 0, len(rows)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if rows[mid][0] <= after:
                        lo = mid + 1
                    else:
                        hi = mid
                out = rows[lo:]
                reset = False
        else:
            out = self._window(rows, window)
        latest = rows[-1][0] if rows else None
        age_ms = (now - last_received) * 1000.0 if last_received else None
        status = {
            "reason": reason,
            "control": control,
            "service": service,
            "rate_hz": round(rate, 2),
            "age_ms": round(age_ms, 1) if age_ms is not None else None,
            "latest_time_ms": latest,
            "server_time_ms": int(now * 1000),
            "row_count": len(rows),
            "epoch": current_epoch,
            "file": self.path,
        }
        return {
            "epoch": current_epoch,
            "reset": reset,
            "rows": [list(row) for row in out],
            "status": status,
        }


HTML = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AX650 自瞄实时监控</title>
<style>
:root{
  --bg:#0b1220; --panel:#111b2c; --plot:#0d1626; --border:#22324c;
  --text:#e6edf7; --muted:#8ea0ba; --grid:#1b2a40; --axis:#33465f;
  --cyan:#22d3ee; --amber:#fbbf24; --green:#34d399; --red:#f87171;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{
  min-height:100vh; background:radial-gradient(1200px 600px at 20% -10%,#14213a 0%,var(--bg) 55%);
  color:var(--text); font-family:"Segoe UI","Microsoft YaHei","PingFang SC",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;
}
.top{display:flex; justify-content:space-between; align-items:center; gap:16px; padding:20px 28px 12px}
h1{margin:0; font-size:23px; font-weight:650; letter-spacing:.2px}
.sub{margin-top:5px; color:var(--muted); font-size:12.5px}
.pills{display:flex; gap:8px; align-items:center; flex-wrap:wrap; justify-content:flex-end}
.pill{display:inline-flex; align-items:center; gap:7px; padding:6px 11px; border:1px solid var(--border);
  border-radius:999px; background:rgba(15,23,38,.8); font-size:12px; color:var(--muted); white-space:nowrap}
.dot{width:8px; height:8px; border-radius:50%; background:#64748b; display:inline-block; flex:0 0 auto}
.dot.ok{background:var(--green); box-shadow:0 0 9px rgba(52,211,153,.8)}
.dot.err{background:var(--red); box-shadow:0 0 9px rgba(248,113,113,.8)}
.cards{display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:12px; padding:4px 24px 8px}
.card{background:linear-gradient(180deg,#121d30,#0f1829); border:1px solid var(--border);
  border-radius:13px; padding:12px 14px; min-width:0}
.card .label{font-size:11.5px; color:var(--muted); letter-spacing:.2px}
.card .value{font-size:27px; font-weight:640; margin-top:4px; font-variant-numeric:tabular-nums;
  color:var(--text); line-height:1.15; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
.card .value.small{font-size:19px; margin-top:7px}
.card .sub{margin-top:4px; font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
.card .value.cyan{color:var(--cyan)} .card .value.green{color:var(--green)}
.toolbar{display:flex; align-items:center; gap:16px; flex-wrap:wrap; padding:6px 26px 14px; color:var(--muted); font-size:12.5px}
select,button{background:#0f1a2c; border:1px solid var(--border); color:var(--text); border-radius:8px;
  padding:6px 11px; font-size:12.5px; font-family:inherit; outline:none}
select:hover,button:hover{border-color:#3b567c}
button{cursor:pointer}
.grid{display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; padding:0 24px 10px; max-width:2000px; margin:0 auto}
.chart-card{background:linear-gradient(180deg,#121d30,#0f1829); border:1px solid var(--border);
  border-radius:14px; padding:12px 12px 8px; min-width:0}
.chart-head{display:flex; justify-content:space-between; align-items:baseline; gap:12px; padding:2px 6px 4px}
.chart-head h2{margin:0; font-size:14.5px; font-weight:620; color:#dbe7f7}
.chart-val{font-size:12px; color:var(--muted); font-variant-numeric:tabular-nums; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
canvas{display:block; width:100%; height:280px}
footer{padding:2px 28px 26px; color:var(--muted); font-size:11.5px}
.legend-note{color:#69809e}
@media (max-width:1280px){.cards{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media (max-width:900px){
  .top{padding:16px 16px 8px; align-items:flex-start}
  .cards{grid-template-columns:repeat(2,minmax(0,1fr)); padding:4px 14px 8px}
  .grid{grid-template-columns:1fr; padding:0 14px 10px}
  .toolbar{padding:6px 16px 12px}
  canvas{height:240px}
  footer{padding:2px 16px 20px}
}
</style>
</head>
<body>
<header class="top">
  <div>
    <h1>AX650 自瞄实时监控</h1>
    <div class="sub">下位机实时位置（UART 反馈） · 目标偏差（规划目标角度 − 反馈角度）</div>
  </div>
  <div class="pills">
    <span class="pill"><span id="connDot" class="dot"></span><span id="connText">连接中…</span></span>
    <span class="pill" id="dataAge">--</span>
  </div>
</header>

<section class="cards">
  <div class="card"><div class="label">下位机 Yaw 反馈</div><div class="value cyan" id="cardFbYaw">--</div><div class="sub">deg · UART</div></div>
  <div class="card"><div class="label">下位机 Pitch 反馈</div><div class="value cyan" id="cardFbPitch">--</div><div class="sub">deg · UART</div></div>
  <div class="card"><div class="label">目标偏差 Yaw</div><div class="value green" id="cardDevYaw">--</div><div class="sub">deg · 目标 − 反馈</div></div>
  <div class="card"><div class="label">目标偏差 Pitch</div><div class="value green" id="cardDevPitch">--</div><div class="sub">deg · 目标 − 反馈</div></div>
  <div class="card"><div class="label">目标状态</div><div class="value small" id="cardTarget">--</div><div class="sub" id="cardTargetSub">--</div></div>
  <div class="card"><div class="label">采样 / 服务</div><div class="value small" id="cardRate">-- Hz</div><div class="sub" id="cardService">robocore --</div></div>
</section>

<section class="toolbar">
  <label>时间窗
    <select id="windowSel">
      <option value="10">10 s</option>
      <option value="20" selected>20 s</option>
      <option value="60">60 s</option>
      <option value="120">120 s</option>
    </select>
  </label>
  <button id="pauseBtn">暂停</button>
  <span id="infoText">--</span>
</section>

<main class="grid">
  <div class="chart-card">
    <div class="chart-head"><h2>下位机实时位置 Yaw</h2><span class="chart-val" id="valFbYaw">--</span></div>
    <canvas id="cFbYaw"></canvas>
  </div>
  <div class="chart-card">
    <div class="chart-head"><h2>下位机实时位置 Pitch</h2><span class="chart-val" id="valFbPitch">--</span></div>
    <canvas id="cFbPitch"></canvas>
  </div>
  <div class="chart-card">
    <div class="chart-head"><h2>目标偏差 Yaw（目标角度 − 反馈）</h2><span class="chart-val" id="valDevYaw">--</span></div>
    <canvas id="cDevYaw"></canvas>
  </div>
  <div class="chart-card">
    <div class="chart-head"><h2>目标偏差 Pitch（目标角度 − 反馈）</h2><span class="chart-val" id="valDevPitch">--</span></div>
    <canvas id="cDevPitch"></canvas>
  </div>
</main>

<footer>
  数据源：<span id="filePath">--</span> · AX650_AIM_TRACE 遥测 · pose_source=UART
  <span class="legend-note"> · 反馈为下位机 35 字节串口帧解析结果；偏差在规划线程按“目标角度 − 当前反馈角度”计算</span>
</footer>

<script>
(function(){
  "use strict";
  const T = 0, CTL = 1, TY = 2, TP = 3, FY = 4, FP = 5, DY = 6, DP = 7;
  const KEEP_MS = 128000;
  const COLORS = {
    grid: "#1b2a40", axis: "#33465f", text: "#8ea0ba", bright: "#dbe7f7",
    cyan: "#22d3ee", amber: "#fbbf24", green: "#34d399", red: "#f87171"
  };
  const REASON_TEXT = {
    none: "跟踪中", no_target: "等待目标", invalid_target: "目标无效",
    expired_state: "预测过期", expired_observation: "观测过期",
    future_state: "时间异常", future_observation: "时间异常",
    invalid_bullet_speed: "弹速无效", no_visible_armor: "无可见装甲",
    ballistic_unreachable: "弹道不可达", solver_not_converged: "求解未收敛",
    invalid_solution: "解无效"
  };
  const state = {
    epoch: null, rows: [], lastT: 0, windowSec: 20, paused: false,
    connected: false, busy: false, status: {}, offset: null, lastOkAt: 0,
    shownRows: 0, shownValid: 0, error: null
  };
  const $ = (id) => document.getElementById(id);

  function fmt(v, d) {
    if (v === null || v === undefined || !isFinite(v)) return "--";
    return Number(v).toFixed(d === undefined ? 3 : d);
  }
  function signed(v, d) {
    if (v === null || v === undefined || !isFinite(v)) return "--";
    return (v >= 0 ? "+" : "") + Number(v).toFixed(d === undefined ? 3 : d);
  }
  function setCard(id, text) { const node = $(id); if (node) node.textContent = text; }

  function applyData(data) {
    const reset = !!data.reset || data.epoch !== state.epoch;
    if (reset) { state.rows = []; state.lastT = 0; }
    state.epoch = data.epoch;
    state.status = data.status || {};
    if (state.status.server_time_ms != null && state.status.latest_time_ms != null) {
      state.offset = state.status.server_time_ms - state.status.latest_time_ms;
    }
    for (const row of (data.rows || [])) {
      state.rows.push(row);
      if (row[T] > state.lastT) state.lastT = row[T];
    }
    if (state.rows.length === 0) state.lastT = 0;
    const cutoff = state.lastT - KEEP_MS;
    if (state.rows.length && state.rows[0][T] < cutoff) {
      let idx = 0;
      while (idx < state.rows.length && state.rows[idx][T] < cutoff) idx++;
      if (idx > 0) state.rows.splice(0, idx);
    }
    render();
  }

  function reasonText(reason) { return REASON_TEXT[reason] || reason || "--"; }

  function render() {
    const rows = state.rows;
    let visible = [];
    if (rows.length) {
      const end = rows[rows.length - 1][T];
      const start = end - state.windowSec * 1000;
      let lo = 0, hi = rows.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (rows[mid][T] < start) lo = mid + 1; else hi = mid;
      }
      visible = rows.slice(lo);
    }
    state.shownRows = visible.length;
    let validCount = 0;
    for (const row of visible) if (row[CTL] === 1) validCount++;
    state.shownValid = validCount;
    const last = visible.length ? visible[visible.length - 1] : null;
    let lastValid = null;
    for (let i = visible.length - 1; i >= 0; i--) {
      if (visible[i][CTL] === 1) { lastValid = visible[i]; break; }
    }

    setCard("cardFbYaw", last ? fmt(last[FY]) + "°" : "--");
    setCard("cardFbPitch", last ? fmt(last[FP]) + "°" : "--");
    setCard("cardDevYaw", lastValid ? signed(lastValid[DY]) + "°" : "--");
    setCard("cardDevPitch", lastValid ? signed(lastValid[DP]) + "°" : "--");
    $("valFbYaw").textContent = last ? "当前 " + fmt(last[FY]) + "°" : "--";
    $("valFbPitch").textContent = last ? "当前 " + fmt(last[FP]) + "°" : "--";

    for (const item of [["valDevYaw", DY], ["valDevPitch", DP]]) {
      const values = [];
      for (const row of visible) if (row[CTL] === 1) values.push(row[item[1]]);
      if (values.length) {
        let maxAbs = 0, sumSq = 0;
        for (const v of values) { maxAbs = Math.max(maxAbs, Math.abs(v)); sumSq += v * v; }
        $(item[0]).textContent = "max|e| " + maxAbs.toFixed(3) + "° · RMS " +
          Math.sqrt(sumSq / values.length).toFixed(3) + "°";
      } else {
        $(item[0]).textContent = "无有效目标";
      }
    }

    const status = state.status;
    const targetNode = $("cardTarget");
    let targetLabel = "--";
    if (status.reason) {
      if (status.control === 1 && status.reason === "none") targetLabel = "跟踪中";
      else if (status.reason === "no_target") targetLabel = "等待目标";
      else targetLabel = reasonText(status.reason);
    }
    targetNode.textContent = targetLabel;
    targetNode.style.color = (status.control === 1 && status.reason === "none") ? COLORS.green
      : (status.reason === "no_target" ? COLORS.amber : (status.reason ? COLORS.red : COLORS.bright));
    $("cardTargetSub").textContent = (status.reason || "reason --") +
      " · 窗口内有效 " + validCount + " 点";
    setCard("cardRate", (status.rate_hz != null ? Number(status.rate_hz).toFixed(1) : "--") + " Hz");
    setCard("cardService", "robocore " + (status.service || "--"));
    $("filePath").textContent = status.file || "--";
    $("infoText").textContent = "窗口内 " + visible.length + " 行 · 有效目标 " +
      validCount + " 行" + (state.offset != null ?
      " · 数据起点 " + new Date(state.offset).toLocaleTimeString() : "");

    drawChart("cFbYaw", visible, { type: "pos", col: FY, targetCol: TY });
    drawChart("cFbPitch", visible, { type: "pos", col: FP, targetCol: TP });
    drawChart("cDevYaw", visible, { type: "dev", col: DY });
    drawChart("cDevPitch", visible, { type: "dev", col: DP });
    updateConn();
  }

  function niceStep(span, target) {
    if (!(span > 0) || !isFinite(span)) return 1;
    const raw = span / target;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    let step;
    if (norm <= 1) step = 1; else if (norm <= 2) step = 2;
    else if (norm <= 5) step = 5; else step = 10;
    return step * mag;
  }
  function tickDigits(step) {
    if (step >= 1) return 0;
    return Math.min(4, Math.ceil(-Math.log10(step) - 1e-9));
  }
  function timeLabel(t, relative) {
    if (!relative && state.offset != null) {
      const d = new Date(t + state.offset);
      const p = (n) => String(n).padStart(2, "0");
      return p(d.getHours()) + ":" + p(d.getMinutes()) + ":" + p(d.getSeconds());
    }
    return (t / 1000).toFixed(1) + "s";
  }
  function drawGrid(ctx, x0, x1, y0, y1, tStart, tEnd, yMin, yMax, relative) {
    ctx.fillStyle = "#0d1626";
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.font = '11px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.fillStyle = COLORS.text;
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    const yStep = niceStep(yMax - yMin, 5);
    const yDigits = tickDigits(yStep);
    let y = Math.ceil(yMin / yStep) * yStep;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    while (y <= yMax + 1e-9) {
      const py = y1 - (y - yMin) / (yMax - yMin) * (y1 - y0);
      if (py >= y0 - 0.5 && py <= y1 + 0.5) {
        ctx.beginPath(); ctx.moveTo(x0, py); ctx.lineTo(x1, py); ctx.stroke();
        ctx.fillText(y.toFixed(yDigits), x0 - 7, py);
      }
      y += yStep;
    }
    const xSpan = tEnd - tStart;
    const xStep = niceStep(xSpan, 6);
    let t = Math.ceil(tStart / xStep) * xStep, count = 0;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    while (t <= tEnd + 1e-6 && count < 12) {
      const px = x0 + (t - tStart) / xSpan * (x1 - x0);
      if (px >= x0 - 0.5 && px <= x1 + 0.5) {
        ctx.beginPath(); ctx.moveTo(px, y0); ctx.lineTo(px, y1); ctx.stroke();
        ctx.fillText(timeLabel(t, relative), px, y1 + 7);
      }
      t += xStep; count++;
    }
    ctx.strokeStyle = COLORS.axis;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.textAlign = "right";
    ctx.fillText("deg", x0 - 7, y0 - 15);
  }
  function plotEmpty(ctx, x0, x1, y0, y1, message) {
    drawGrid(ctx, x0, x1, y0, y1, 0, 10000, -1, 1, true);
    ctx.fillStyle = COLORS.red;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = '15px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.fillText(message, (x0 + x1) / 2, (y0 + y1) / 2 - 6);
    ctx.fillStyle = COLORS.text;
    ctx.font = '12px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.fillText("等待装甲板进入相机视野", (x0 + x1) / 2, (y0 + y1) / 2 + 20);
  }
  function drawSeries(ctx, pts, color, width, dash, tStart, tEnd, yMin, yMax, x0, x1, y0, y1) {
    if (!pts.length) return;
    const mapX = (t) => x0 + (t - tStart) / (tEnd - tStart) * (x1 - x0);
    const mapY = (v) => y1 - (v - yMin) / (yMax - yMin) * (y1 - y0);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.setLineDash(dash || []);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, x1 - x0, y1 - y0);
    ctx.clip();
    let seg = [];
    const flush = () => {
      if (!seg.length) return;
      let stride = Math.max(1, Math.ceil(seg.length / (2 * (x1 - x0))));
      ctx.beginPath();
      for (let i = 0; i < seg.length; i += stride) {
        const px = mapX(seg[i][0]), py = mapY(seg[i][1]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      if (seg.length === 1 && stride === 1) {
        ctx.lineTo(mapX(seg[0][0]) + 0.1, mapY(seg[0][1]));
      }
      ctx.stroke();
      if (seg.length <= 2) {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(mapX(seg[0][0]), mapY(seg[0][1]), 2, 0, Math.PI * 2);
        ctx.fill();
      }
      seg = [];
    };
    for (const p of pts) {
      if (seg.length && p[0] - seg[seg.length - 1][0] > 300) flush();
      seg.push(p);
    }
    flush();
    ctx.restore();
    ctx.setLineDash([]);
  }
  function drawLegend(ctx, x0, y0, items) {
    let x = x0 + 8;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = '11.5px "Segoe UI","Microsoft YaHei",sans-serif';
    for (const item of items) {
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(item.dash || []);
      ctx.beginPath(); ctx.moveTo(x, y0 + 14); ctx.lineTo(x + 20, y0 + 14); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = COLORS.text;
      ctx.fillText(item.label, x + 26, y0 + 14);
      x += 26 + ctx.measureText(item.label).width + 18;
    }
  }
  function drawChart(canvasId, visible, opt) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const cssW = canvas.clientWidth, cssH = canvas.clientHeight;
    if (cssW <= 0 || cssH <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    const W = Math.round(cssW * dpr), H = Math.round(cssH * dpr);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const x0 = 58, x1 = cssW - 14, y0 = 26, y1 = cssH - 30;
    if (!visible.length) {
      drawGrid(ctx, x0, x1, y0, y1, 0, 1000, -1, 1);
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = '14px "Segoe UI","Microsoft YaHei",sans-serif';
      ctx.fillText("等待遥测数据…", (x0 + x1) / 2, (y0 + y1) / 2);
      return;
    }
    const tEnd = visible[visible.length - 1][T];
    const tStart = tEnd - state.windowSec * 1000;
    const series = [];
    if (opt.type === "pos") {
      series.push({ label: "下位机反馈", color: COLORS.cyan, width: 1.7, dash: null,
        pts: visible.map((r) => [r[T], r[opt.col]]) });
      const target = [];
      for (const r of visible) if (r[CTL] === 1) target.push([r[T], r[opt.targetCol]]);
      if (target.length) series.push({ label: "目标角度", color: COLORS.amber, width: 1.5,
        dash: [6, 4], pts: target });
    } else {
      const points = [];
      for (const r of visible) if (r[CTL] === 1) points.push([r[T], r[opt.col]]);
      if (!points.length) {
        plotEmpty(ctx, x0, x1, y0, y1, "当前无有效目标（相机未检测到装甲板）");
        return;
      }
      series.push({ label: "目标偏差", color: COLORS.green, width: 1.9, dash: null, pts: points });
    }
    let yMin = Infinity, yMax = -Infinity;
    for (const s of series) for (const p of s.pts) {
      if (p[1] < yMin) yMin = p[1];
      if (p[1] > yMax) yMax = p[1];
    }
    const span = yMax - yMin;
    if (!(span > 1e-9)) {
      const pad = Math.max(Math.abs(yMax) * 0.002, 0.05);
      yMin -= pad; yMax += pad;
    } else {
      yMin -= span * 0.10; yMax += span * 0.10;
    }
    drawGrid(ctx, x0, x1, y0, y1, tStart, tEnd, yMin, yMax);
    for (const s of series) drawSeries(ctx, s.pts, s.color, s.width, s.dash,
      tStart, tEnd, yMin, yMax, x0, x1, y0, y1);
    drawLegend(ctx, x0, y0, series);
  }
  function updateConn() {
    const dot = $("connDot"), text = $("connText"), age = $("dataAge");
    if (state.paused) { dot.className = "dot"; text.textContent = "已暂停"; }
    else if (state.connected) { dot.className = "dot ok"; text.textContent = "实时连接"; }
    else { dot.className = "dot err"; text.textContent = "连接断开"; }
    const status = state.status;
    if (state.paused) { age.textContent = "已暂停"; age.style.color = ""; return; }
    if (status.age_ms != null) {
      const ageS = Math.max(0, status.age_ms / 1000) +
        (state.connected ? (performance.now() - state.lastOkAt) / 1000 : 0);
      age.textContent = ageS < 0.3 ? "数据延迟 <0.3 s" : "数据延迟 " + ageS.toFixed(1) + " s";
      age.style.color = ageS > 2 ? COLORS.amber : "";
    } else {
      age.textContent = "--";
    }
  }

  async function tick() {
    if (state.paused || state.busy) return;
    state.busy = true;
    let url;
    if (state.epoch === null) url = "/api/data?window=128";
    else url = "/api/data?after=" + state.lastT + "&epoch=" + state.epoch + "&window=128";
    try {
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      state.connected = true;
      state.error = null;
      state.lastOkAt = performance.now();
      applyData(data);
    } catch (err) {
      state.connected = false;
      state.error = String(err);
      updateConn();
    } finally {
      state.busy = false;
    }
  }
  setInterval(tick, 250);
  $("windowSel").addEventListener("change", (event) => {
    state.windowSec = Number(event.target.value) || 20;
    render();
  });
  $("pauseBtn").addEventListener("click", () => {
    state.paused = !state.paused;
    $("pauseBtn").textContent = state.paused ? "继续" : "暂停";
    if (!state.paused) state.lastOkAt = performance.now();
    updateConn();
  });
  window.addEventListener("resize", () => render());
  updateConn();
  tick();
})();
</script>
</body>
</html>
'''


class Handler(BaseHTTPRequestHandler):
    telemetry = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, content_type):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, HTML, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/data":
            query = parse_qs(parsed.query)
            try:
                window = float(query.get("window", ["128"])[0])
                window = max(1.0, min(window, 600.0))
            except ValueError:
                window = 128.0
            after = None
            epoch = None
            if "after" in query:
                try:
                    after = float(query["after"][0])
                except ValueError:
                    after = None
            if "epoch" in query:
                try:
                    epoch = int(query["epoch"][0])
                except ValueError:
                    epoch = None
            try:
                data = self.telemetry.snapshot(window, after, epoch)
                body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            except Exception as exc:
                body = json.dumps({"error": str(exc)})
                self._send(500, body, "application/json; charset=utf-8")
                return
            self._send(200, body, "application/json; charset=utf-8")
            return
        if parsed.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._send(404, "not found", "text/plain; charset=utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="/root/Projects/aim/aim-trace-latest.csv")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-rows", type=int, default=60000)
    args = parser.parse_args()

    telemetry = Telemetry(args.file, args.max_rows)
    Handler.telemetry = telemetry
    tailer = threading.Thread(target=telemetry.run, daemon=True)
    tailer.start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print("aim-web listening on http://%s:%d (file=%s)" %
          (args.host, args.port, args.file), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        telemetry._stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
