"use strict";
const $ = (id) => document.getElementById(id);
const sliders = ["speed", "side", "turn"].map($);
const presets = [...document.querySelectorAll("[data-v]")];
let socket,
  sample,
  historyData = [],
  lastUrl,
  lab = 0;
let controlsChanged = 0;
const lessons = [
  {
    name: "走 6 秒，能走出 3 米吗？",
    text: "让 G1 从静止开始，以 0.50 m/s 的目标速度前进。观察左右膝的交替弯曲，对比目标距离和实际位移。",
    action: "trial",
    running: "walk",
    done: "done",
    duration: 6,
  },
  {
    name: "站着不动也需要控制吗？",
    text: "回到初始姿态，撤去电机力矩。用四分之一速度观察 1 秒内骨盆高度的变化和膝盖的弯曲。",
    action: "drop",
    running: "drop",
    done: "dropped",
    duration: 1,
  },
];

function send(op, value) {
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ op, value }));
  }
}

function link() {
  const ws = new WebSocket("ws://" + location.host + "/ws");
  socket = ws;
  ws.binaryType = "blob";
  ws.onmessage = ({ data }) => {
    if (typeof data !== "string") {
      const url = URL.createObjectURL(new Blob([data], { type: "image/jpeg" }));
      $("scene").src = url;
      if (lastUrl) URL.revokeObjectURL(lastUrl);
      lastUrl = url;
      return;
    }
    const state = JSON.parse(data);
    if (state.history) {
      historyData = state.history;
      sample = undefined;
      return;
    }
    if (state.error) {
      $("warning").hidden = false;
      $("warning").textContent = state.error;
      return;
    }
    if (!$("link").classList.contains("ok")) {
      $("link").className = "status ok";
      $("link").textContent = state.ros ? "ROS 2 已连接" : "本机已连接";
    }
    render(state);
  };
  ws.onclose = () => {
    $("link").className = "status";
    $("link").textContent = "已断开";
    $("warning").textContent = "连接已断开，正在重连。请检查启动终端。";
    $("warning").hidden = false;
    setTimeout(link, 2000);
  };
}

function render(state) {
  if (state.backend !== sample?.backend) {
    const title = { mujoco: "MuJoCo", physx: "独立 PhysX", newton: "Newton / MJWarp" }[
      state.backend
    ];
    $("engine").textContent = title;
    $("stageBackend").textContent = title + "  ·  29 轴";
    $("engineInfo").textContent =
      state.backend === "mujoco"
        ? "MuJoCo 动力学与显示 · 仅限仿真"
        : title + " 动力学 · MuJoCo 显示";
    $("scene").alt = title + " 中的宇树 G1 实时仿真";
    document.title = "G1 · " + title + (state.ros ? " · ROS 2" : "");
  }
  if (state.policy !== sample?.policy) {
    document.querySelector("h1").textContent =
      state.policy === "student" ? "G1 学生策略" : "G1 运动实验室";
  }
  const fresh = !sample || state.revision !== sample.revision;
  if (historyData.length && state.t < historyData.at(-1)[0]) historyData = [];
  if (!historyData.length || state.t !== historyData.at(-1)[0]) {
    historyData.push([state.t, ...state.knees]);
    while (historyData.length && state.t - historyData[0][0] > 6) historyData.shift();
  }
  if (!sample || state.lesson !== sample.lesson) {
    if (state.lesson === "drop" || (state.lesson === "dropped" && !sample)) lab = 1;
    if (state.lesson === "walk" || (state.lesson === "done" && !sample)) lab = 0;
  }
  sample = state;
  $("time").textContent = state.t.toFixed(2) + " s";
  $("runState").textContent = state.paused ? "已暂停" : "仿真中";
  $("runState").classList.toggle("still", state.paused);
  $("playText").textContent = state.paused ? "继续" : "暂停";
  $("pause").setAttribute("aria-label", state.paused ? "继续仿真" : "暂停仿真");
  $("playIcon").setAttribute("d", state.paused ? "M6 4l13 8-13 8Z" : "M8 5v14M16 5v14");
  $("warning").hidden = state.active && !state.fallen;
  $("warning").textContent = state.active ? "检测到跌倒，按 R 重置" : "电机已关闭 · 按 R 恢复控制";
  $("source").textContent =
    state.source === "ros" ? "ROS 2 控制中" : state.active ? "本地策略" : "无力矩";
  $("note").textContent = state.ros
    ? "收到 /cmd_vel 后由 ROS 2 接管。停止发送 0.5 秒后，自动发出站定指令。"
    : "向前、向左和向左转均为正值。按 X 站定，空格暂停。";
  if (fresh) {
    $("view").value = state.view;
    $("rate").value = String(state.rate);
  }
  for (const id of ["x", "y", "vx", "z"]) {
    $(id).textContent = (Math.abs(state[id]) < 0.005 ? 0 : state[id]).toFixed(2);
  }
  if (performance.now() - controlsChanged > 100 || state.source === "ros" || state.paused) {
    sliders.forEach((el, i) => {
      if (!el.matches(":active")) el.value = state.cmd[i];
      $(el.id + "Val").textContent = state.cmd[i].toFixed(2);
    });
  }
  for (const b of presets) {
    const values = b.dataset.v.split(",").map(Number);
    b.classList.toggle(
      "selected",
      state.active && values.every((v, i) => Math.abs(v - state.cmd[i]) < 0.001),
    );
  }
  for (const el of [...sliders, ...presets]) el.disabled = state.source === "ros";
  updateLesson();
  plot();
}

function updateLesson() {
  const item = lessons[lab];
  $("number").textContent = "实验 0" + (lab + 1) + " / 02";
  $("prev").disabled = lab === 0;
  $("next").disabled = lab === 1;
  $("lessonTitle").textContent = item.name;
  const doing = sample?.lesson === item.running;
  const done = sample?.lesson === item.done;
  $("progress").hidden = !doing;
  $("progress").value = doing ? sample.t / item.duration : 0;
  $("trial").disabled = sample?.source === "ros";
  $("trialText").textContent = doing ? "重新开始" : done ? "再做一次" : "开始实验";
  let text = item.text;
  if (doing && lab === 0) {
    text = "观察两条膝关节角度曲线。运行到 6 秒时，模拟器会自动暂停。";
  } else if (done && lab === 0) {
    text =
      "实际前进 " +
      sample.x.toFixed(3) +
      " 米，相差 " +
      Math.abs(3 - sample.x).toFixed(3) +
      " 米。Y 轴位移 " +
      sample.y.toFixed(3) +
      " 米。换个后端再看，前进距离相近时，侧移方向相同吗？";
  } else if (done) {
    text =
      "骨盆高度从 " +
      sample.startHeight.toFixed(3) +
      " 米降至 " +
      sample.z.toFixed(3) +
      " 米。站立时控制器需要持续调整关节。按 R 恢复，再比较两者的高度。";
  }
  $("lessonText").textContent = text;
  const review = $("review");
  review.hidden = !done;
  if (done && (sample.backend !== "mujoco" || sample.policy === "student")) {
    review.href = "/lessons#lesson-10";
    review.textContent = "换一个后端对照 →";
  } else if (done) {
    review.href = lab === 0 ? "/study" : "/study#stand";
    review.textContent = lab === 0 ? "分解 6 秒位移差距 →" : "对比四种站立条件 →";
  }
}

function plot() {
  const canvas = $("plot"),
    ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1,
    w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const yTop = Math.max(
    0.8,
    Math.ceil(Math.max(0, ...historyData.flatMap((row) => row.slice(1))) * 2) / 2,
  );
  const lo = -0.1,
    x = 34;
  function py(v) {
    return 11 + ((yTop - v) / (yTop - lo)) * (h - 32);
  }
  ctx.font = "11px monospace";
  ctx.fillStyle = "#667978";
  ctx.lineWidth = 1;
  for (const y of [0, yTop / 2, yTop]) {
    ctx.fillText(y.toFixed(1), 0, py(y) + 3);
    ctx.beginPath();
    ctx.moveTo(x, py(y));
    ctx.lineTo(w, py(y));
    ctx.strokeStyle = "#e5eceb";
    ctx.stroke();
  }
  ctx.fillText("−6 s", x, h - 4);
  ctx.fillText("−3 s", (x + w) / 2 - 12, h - 4);
  ctx.fillText("0 s", w - 21, h - 4);
  if (!sample) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, 0, w - x, h - 18);
  ctx.clip();
  for (let i = 1; i < 3; i++) {
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.strokeStyle = i === 1 ? "#0d9274" : "#ce782b";
    ctx.beginPath();
    historyData.forEach((row, k) => {
      const px = w - ((sample.t - row[0]) / 6) * (w - x);
      if (!k) ctx.moveTo(px, py(row[i]));
      else ctx.lineTo(px, py(row[i]));
    });
    ctx.stroke();
  }
  ctx.restore();
}

for (const id of ["reset", "pause", "step"]) $(id).onclick = () => send(id);
$("view").onchange = (e) => send("view", e.target.value);
$("rate").onchange = (e) => send("rate", Number(e.target.value));
$("prev").onclick = () => {
  lab = 0;
  updateLesson();
};
$("next").onclick = () => {
  lab = 1;
  updateLesson();
};
$("trial").onclick = () => {
  send(lessons[lab].action);
  if (innerWidth < 960) document.querySelector(".stage").scrollIntoView({ block: "start" });
};
$("guide").onclick = () => $("help").showModal();
for (const el of sliders) {
  el.oninput = () => {
    controlsChanged = performance.now();
    $(el.id + "Val").textContent = Number(el.value).toFixed(2);
    send(
      "move",
      sliders.map((s) => Number(s.value)),
    );
  };
}
presets.forEach((b) => (b.onclick = () => send("move", b.dataset.v.split(",").map(Number))));
const keys = {
  w: [0.5, 0, 0],
  s: [-0.35, 0, 0],
  a: [0, 0.28, 0],
  d: [0, -0.28, 0],
  q: [0.45, 0, 0.2],
  e: [0.45, 0, -0.2],
  x: [0, 0, 0],
};
window.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || $("help").open) return;
  const key = e.key.toLowerCase();
  if (Object.hasOwn(keys, key)) send("move", keys[key]);
  else if (key === "r") send("reset");
  else if (key === " " && !e.target.matches("select,button:focus-visible")) {
    e.preventDefault();
    send("pause");
  }
});
window.addEventListener("resize", plot);
link();
