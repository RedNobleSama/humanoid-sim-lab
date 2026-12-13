"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const report = JSON.parse($("data").textContent);
  if (!report) {
    $("empty").hidden = false;
    return;
  }
  $("report").hidden = false;
  const { training: t, walks, scores, results } = report;
  const stages = ["expert", "first", "student"];
  const labels = ["官方策略", "第 1 轮", "第 " + t.epochs + " 轮"];
  const colors = ["#4366ae", "#ba5e22", "#06745d"];
  const fmt = (v, n = 3) => Number(v).toFixed(n);
  const count = (v) => Number(v).toLocaleString("zh-CN");
  const intro =
    "用 " +
    count(t.train) +
    " 帧训练一个 " +
    count(t.parameters) +
    " 参数的学生网络，另留出 " +
    count(t.validation) +
    " 帧独立评估。";
  $("intro").textContent = intro;
  $("revision").textContent =
    report.label +
    " · " +
    report.axes +
    " 轴　/　行为克隆　/　种子 " +
    t.seed +
    "　/　" +
    t.id;
  $("decision").textContent =
    "跨仿真测试　" +
    results.filter((r) => r.passed).length +
    " / " +
    results.length +
    " 组通过";
  $("parity").textContent =
    "PyTorch 与 ONNX 的最大动作差为 " +
    Number(t.export.student.max_abs).toExponential(2) +
    "。两边使用相同的留出输入。";
  const elem = (tag, text, cls = "") => {
    const e = document.createElement(tag);
    e.textContent = text;
    e.className = cls;
    return e;
  };
  for (const trial of results) {
    const row = elem("div", "", "line" + (trial.passed ? "" : " bad"));
    row.append(
      elem("b", trial.case.name),
      elem("span", fmt(trial.gap_m) + " m　" + fmt(trial.gap_deg, 2) + "°"),
      elem("span", trial.passed ? "通过" : "待检查"),
    );
    if (!trial.passed) {
      row.title = trial.errors.join("。");
    }
    $("cases").append(row);
  }
  const tick = $("tick"),
    epoch = $("epoch");
  epoch.max = t.epochs;
  epoch.value = t.epochs;
  const l = 53;
  function plot(id, series, hues, pos, unit, bound, lower, upper) {
    const canvas = $(id),
      ctx = canvas.getContext("2d");
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      scale = window.devicePixelRatio || 1;
    const right = w - 21,
      top = 14,
      bottom = h - 26;
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    ctx.scale(scale, scale);
    const x = (i) => l + ((right - l) * i) / bound,
      y = (v) => top + ((bottom - top) * (upper - v)) / (upper - lower);
    const rule = (a, b, c, d, color = "#e2eae8") => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(a, b);
      ctx.lineTo(c, d);
      ctx.stroke();
    };
    ctx.font = "12px system-ui";
    ctx.fillStyle = "#56726b";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const v = lower + ((upper - lower) * i) / 4;
      rule(l, y(v), right, y(v));
      ctx.fillText(
        fmt(v, id === "loss" ? 3 : upper > 15 ? 1 : 2),
        l - 7,
        y(v) + 4,
      );
    }
    ctx.textAlign = "center";
    const step =
      id === "plot" ? (w < 360 ? 100 : 50) : Math.max(1, Math.ceil(bound / 4));
    for (let i = 0; i <= bound; i += step) {
      rule(x(i), top, x(i), bottom);
      ctx.fillText(unit(i), x(i), h - 6);
    }
    rule(x(pos), top, x(pos), bottom, "#77948b");
    series.forEach((data, index) => {
      ctx.strokeStyle = hues[index];
      ctx.lineWidth = 2;
      ctx.setLineDash(id === "plot" && index === 0 ? [6, 3] : []);
      ctx.beginPath();
      data.forEach((v, j) => ctx.lineTo(x(j + 1), y(v)));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.fillStyle = hues[index];
      ctx.arc(x(pos), y(data[pos - 1]), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = "white";
      ctx.stroke();
    });
  }
  function showWalk() {
    const backend = Number($("physics").value),
      column = Number($("signal").value),
      i = Number(tick.value);
    const dim = column + backend;
    const data = stages.map((k) => walks[k].map((r) => r[dim]));
    const flat = data.flat(),
      low = Math.min(0, ...flat),
      high = Math.max(0.05, ...flat);
    const margin = (high - low) * 0.05;
    plot(
      "plot",
      data,
      colors,
      i + 1,
      (n) => n / 50 + "s",
      300,
      low < 0 ? low - margin : 0,
      high + margin,
    );
    $("time").textContent = fmt((i + 1) / 50, 2) + " s";
    $("readings").replaceChildren();
    const metric = backend ? 1 : 0;
    stages.forEach((key, j) => {
      const fall = scores[key].metrics[metric].fall_s;
      const row = elem("div", "", "line"),
        box = elem("div", "");
      const label = elem("span", labels[j]);
      label.prepend(elem("i", "", "dot " + key));
      box.append(
        label,
        elem(
          "small",
          fall === null ? "6 秒内未跌倒" : fmt(fall, 2) + " s 首次跌倒",
        ),
      );
      row.append(
        box,
        elem(
          "b",
          fmt(data[j][i], column === 4 ? 2 : 3) + (column === 4 ? "°" : " m"),
        ),
      );
      $("readings").append(row);
    });
    const fallen = scores.first.metrics[metric].fall_s;
    $("fall").disabled = fallen == null;
    $("fall").onclick = () => {
      tick.value = Math.round(fallen * 50) - 1;
      showWalk();
    };
  }
  function showLoss() {
    const data = [1, 2].map((n) => t.curve.map((row) => row[n]));
    const n = Number(epoch.value);
    $("epochText").textContent = n + " 轮";
    $("details").textContent =
      "第 " +
      n +
      " 轮　训练 " +
      fmt(data[0][n - 1], 5) +
      "　留出 " +
      fmt(data[1][n - 1], 5);
    plot(
      "loss",
      data,
      ["#b76323", "#096c56"],
      n,
      (i) => i,
      t.epochs,
      0,
      Math.max(0.01, ...data.flat()) * 1.06,
    );
  }
  $("one").onclick = () => {
    tick.value = 49;
    showWalk();
  };
  $("end").onclick = () => {
    tick.value = 299;
    showWalk();
  };
  $("physics").onchange = $("signal").onchange = tick.oninput = showWalk;
  epoch.oninput = showLoss;
  for (const [id, input, fn, offset] of [
    ["plot", tick, showWalk, 1],
    ["loss", epoch, showLoss, 0],
  ]) {
    const c = $(id);
    c.onclick = (e) => {
      input.value =
        Math.round(
          ((e.clientX - c.getBoundingClientRect().left - l) /
            (c.clientWidth - l - 21)) *
            (Number(input.max) + offset),
        ) - offset;
      fn();
    };
    new ResizeObserver(fn).observe(c);
    fn();
  }
})();
