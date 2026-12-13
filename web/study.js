"use strict";

const $ = (id) => document.getElementById(id);
const samples = JSON.parse($("data").textContent);
const active = { walk: 4, stand: 2 };
let mode;
let run;
const frame = $("frame");
const chart = $("chart");

function text(id, value) {
  $(id).textContent = value;
}
function fixed(number, digits = 3) {
  return (Math.abs(number) < 0.5 * 10 ** -digits ? 0 : number).toFixed(digits);
}
function field(id, label, value) {
  const row = document.createElement("div");
  row.className = "line";
  const b = document.createElement("b");
  b.textContent = value;
  row.append(label, b);
  $(id).append(row);
}
function value(label, n, unit) {
  const block = document.createElement("div"),
    b = document.createElement("strong"),
    small = document.createElement("small");
  block.append(label);
  small.textContent = " " + unit;
  b.append(fixed(n), small);
  block.append(b);
  $("snapshot").append(block);
}
function describe() {
  $("parts").replaceChildren();
  if (mode === "walk") {
    const p = run.parts;
    text("summaryTitle", "6 秒累计位移差距");
    text("total", fixed(100 * p.total, 2) + " cm");
    field("parts", "0 至 1 秒", fixed(p.early * 100, 2) + " cm");
    field("parts", "1 至 6 秒", fixed(p.late * 100, 2) + " cm");
    field("parts", "后 5 秒的平均 X 速度", fixed(p.mean_late) + " m/s");
    const share =
      Math.abs(p.total) > 1e-8
        ? "首秒占总差距的 " + fixed((p.early / p.total) * 100, 1) + "%。"
        : "";
    text(
      "reading",
      "参考位移 " +
        fixed(6 * run.speed) +
        " m，实测 " +
        fixed(p.distance) +
        " m。" +
        share +
        "这组数据说明差距在何时出现，不能单独确定原因。",
    );
    text(
      "exercise",
      "从 0.20 m/s 开始逐档提高目标速度。哪一组在第一秒后仍持续前进？再切到速度曲线看它是否一直跟得上命令。",
    );
    text(
      "method",
      "参考线假定从零时刻起一直以目标速度沿世界 X 轴走。差距按参考位移减去 X 净位移计算，负值表示超出参考线。机身前向速度是局部坐标中的瞬时读数，转向时它与世界 X 方向的速度会有差异。",
    );
  } else {
    const fell = run.fell_at;
    text("summaryTitle", "首次触发跌倒判据");
    text("total", fell === null ? "3 秒内未触发" : fixed(fell, 2) + " s");
    field(
      "parts",
      "第 1 秒基座高度",
      fixed(run.z[Math.round(1 / samples.dt)]) + " m",
    );
    field("parts", "第 3 秒基座高度", fixed(run.z.at(-1)) + " m");
    field("parts", "最低基座高度", fixed(Math.min(...run.z)) + " m");
    text(
      "reading",
      run.gain === null
        ? "全部电机的力矩设为零。观察左膝角度如何改变，再对照仍在工作的默认控制。"
        : "把所有位置增益 Kp 乘以 " +
            fixed(run.gain, 1) +
            "，速度阻尼 Kd 不变。关节位置的误差越大，比例项给出的纠正力矩越大。",
    );
    text(
      "exercise",
      "选 Kp × 0.5，分别查看第 1 秒和最后一帧。看起来还能站住的时刻，能否代表整个实验？再比较撤力时的左膝力矩。",
    );
    text(
      "method",
      "每 20 ms 检查一次，基座低于 " +
        samples.fallHeight.toFixed(2) +
        " m 或基座向上轴与世界竖直方向的夹角超过 60°，即触发本项目的跌倒判据。曲线展示采样时刻的左膝角度和力矩。结果只适用于这一仿真配置。",
    );
  }
}
function selectMode(which) {
  mode = which;
  const walk = mode === "walk";
  $("walk").setAttribute("aria-pressed", String(walk));
  $("stand").setAttribute("aria-pressed", String(!walk));
  text(
    "title",
    walk
      ? "目标速度乘以时间，为什么和实际位移不同？"
      : "看起来站稳了，三秒后还站得住吗？",
  );
  text(
    "intro",
    walk
      ? "从静止出发，固定走 6 秒。切换速度，观察首秒和后 5 秒各差多少。"
      : "目标速度始终为零。依次降低位置增益，再撤去全部力矩，比较同一初始姿态下的变化。",
  );
  text("condition", walk ? "目标速度（m/s）" : "站立条件");
  const metrics = walk
    ? [
        ["x", "前进位移"],
        ["speed", "机身前向速度"],
        ["error", "位移差距"],
      ]
    : [
        ["z", "基座高度"],
        ["knee", "左膝角度"],
        ["torque", "左膝力矩"],
      ];
  $("metric").replaceChildren(
    ...metrics.map(([k, name]) => new Option(name, k)),
  );
  $("options").replaceChildren();
  const group = walk ? samples.walks : samples.stands;
  group.forEach((trial, i) => {
    const b = document.createElement("button");
    b.textContent = walk
      ? fixed(trial.speed, 2)
      : trial.gain === null
        ? "全部撤力"
        : trial.gain === 1
          ? "默认参数"
          : "Kp × " + fixed(trial.gain, 1);
    b.onclick = () => choose(i);
    $("options").append(b);
  });
  choose(active[mode], true);
}
function choose(index, initial = false) {
  active[mode] = index;
  const walk = mode === "walk";
  run = (walk ? samples.walks : samples.stands)[index];
  [...$("options").children].forEach((b, i) =>
    b.setAttribute("aria-pressed", String(i === index)),
  );
  frame.max = run.time.length - 1;
  if (initial) frame.value = frame.max;
  text("event", !walk && run.fell_at !== null ? "跌倒时刻" : "中点");
  describe();
  draw();
}
function series() {
  const key = $("metric").value;
  if (key === "x")
    return [
      run.time.map((t) => run.speed * t),
      run.x,
      "m",
      "理想位移",
      "实际 X 位移",
    ];
  if (key === "speed")
    return [
      run.time.map(() => run.speed),
      run.body_vx,
      "m/s",
      "目标速度",
      "机身前向速度",
    ];
  if (key === "error")
    return [
      run.time.map(() => 0),
      run.time.map((t, i) => run.speed * t - run.x[i]),
      "m",
      "无差距",
      "参考减实测",
    ];
  const unit = { z: "m", knee: "rad", torque: "N·m" }[key];
  return [
    samples.stands[0][key],
    run[key],
    unit,
    "默认参数",
    run.gain === 1 ? "当前组与默认重合" : "当前条件",
  ];
}
function draw() {
  const i = Number(frame.value),
    t = run.time[i];
  const [ref, real, unit, referenceLabel, currentLabel] = series();
  text("ref", referenceLabel);
  text("actual", currentLabel);
  text("time", fixed(t, 2) + " s");
  frame.setAttribute("aria-valuetext", fixed(t, 2) + " 秒");
  $("snapshot").replaceChildren();
  if (mode === "walk") {
    value("理想位移", run.speed * t, "m");
    value("实际 X 位移", run.x[i], "m");
    value("机身前向速度", run.body_vx[i], "m/s");
  } else {
    value("基座高度", run.z[i], "m");
    value("左膝角度", run.knee[i], "rad");
    value("左膝力矩", run.torque[i], "N·m");
  }
  const w = chart.clientWidth,
    h = chart.clientHeight,
    dpr = window.devicePixelRatio || 1;
  chart.width = Math.round(w * dpr);
  chart.height = Math.round(h * dpr);
  const ctx = chart.getContext("2d");
  ctx.scale(dpr, dpr);
  const left = 49,
    right = w - 12,
    top = 20,
    bottom = h - 29;
  if (right <= left) return;
  const min = Math.min(0, ...ref, ...real),
    max = Math.max(0, ...ref, ...real);
  const step = Math.max(0.002, (max - min) / 4),
    scale = 10 ** Math.floor(Math.log10(step));
  const inc =
    [1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10].find((k) => k * scale >= step) * scale;
  const low = Math.floor(min / inc) * inc,
    high = Math.max(Math.ceil(max / inc) * inc, low + inc);
  const x = (s) => left + (s / run.time.at(-1)) * (right - left);
  const y = (v) => bottom - ((v - low) / (high - low)) * (bottom - top);
  ctx.font = "12px system-ui";
  function line(x0, y0, x1, y1, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
  ctx.fillStyle = "#546762";
  ctx.fillText(unit, 4, 11);
  ctx.textAlign = "right";
  for (let v = low; v < high + inc / 2; v += inc) {
    line(left, y(v), right, y(v), "#e0e9e6");
    ctx.fillText(String(Number(v.toFixed(3))), left - 8, y(v) + 4);
  }
  ctx.textAlign = "center";
  for (let s = 0; s <= run.time.at(-1); s++) {
    line(x(s), top, x(s), bottom, s === 1 ? "#9cb8ac" : "#edf3f0");
    ctx.fillText(s + " s", x(s), h - 7);
  }
  function path(values, color, dash) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.3;
    ctx.lineJoin = "round";
    ctx.setLineDash(dash);
    ctx.beginPath();
    values.forEach((v, n) => {
      if (n === 0) ctx.moveTo(left, y(v));
      else ctx.lineTo(x(run.time[n]), y(v));
    });
    ctx.stroke();
    ctx.restore();
  }
  path(ref, "#c76a27", [6, 4]);
  path(real, "#04785c", []);
  line(x(t), top, x(t), bottom, "#48655c");
  for (const [v, c] of [
    [ref[i], "#c76a27"],
    [real[i], "#04785c"],
  ]) {
    ctx.fillStyle = c;
    ctx.beginPath();
    ctx.arc(x(t), y(v), 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}
function jump(time) {
  frame.value = Math.round(time / samples.dt);
  draw();
}
$("walk").onclick = () => selectMode("walk");
$("stand").onclick = () => selectMode("stand");
$("first").onclick = () => jump(0);
$("one").onclick = () => jump(1);
$("event").onclick = () => jump(run.fell_at ?? run.time.at(-1) / 2);
$("last").onclick = () => jump(run.time.at(-1));
$("metric").onchange = draw;
frame.oninput = draw;
chart.onclick = (e) =>
  jump(((e.offsetX - 49) / (chart.clientWidth - 61)) * run.time.at(-1));
window.addEventListener("resize", draw);
selectMode(location.hash === "#stand" ? "stand" : "walk");
