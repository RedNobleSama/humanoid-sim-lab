"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const init = JSON.parse($("experiment").textContent);
  const offline = !!init.record,
    robot = init.robot;
  const pose = HumanoidPose(),
    slider = $("frame");
  const fmt = (v, n = 2) => (Math.abs(v) < 0.5 * 10 ** -n ? 0 : v).toFixed(n);
  const signed = (v) => (v >= 0 ? "+" : "") + Number(v.toFixed(3));
  let model,
    data,
    info,
    idx = 0,
    animation,
    stamp;
  const left = 52,
    right = 17;
  const plots = [
    [
      $("angle"),
      [
        ["target", "#8c6445"],
        ["angle", "#06795e"],
      ],
    ],
    [$("torque"), [["effort", "#3466b8"]]],
  ];

  function chart(canvas, columns) {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!data || !w || !h) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    if (
      canvas.width !== Math.round(w * dpr) ||
      canvas.height !== Math.round(h * dpr)
    ) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    const values = columns.flatMap(([field]) =>
      data.frames.map((f) => f[field]),
    );
    const low = Math.min(...values),
      high = Math.max(...values);
    const pad = Math.max(0.005, (high - low) * 0.07);
    const x = (t) => left + ((w - left - right) * t) / 4;
    const y = (n) =>
      h - 22 - ((h - 32) * (n - low + pad)) / (high - low + 2 * pad);
    const places = high - low < 0.1 ? 3 : high - low < 3 ? 2 : 1;
    c.font = "12px system-ui";
    c.textBaseline = "middle";
    function line(points, color, width = 1) {
      c.beginPath();
      for (const [px, py] of points) c.lineTo(px, py);
      c.strokeStyle = color;
      c.lineWidth = width;
      c.stroke();
    }
    c.fillStyle = "#f0f6f4";
    c.fillRect(x(1.5), 8, x(2.5) - x(1.5), h - 28);
    c.fillStyle = "#58736d";
    c.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const v = low - pad + (i * (high - low + 2 * pad)) / 4;
      line(
        [
          [x(0), y(v)],
          [x(4), y(v)],
        ],
        "#dae6e3",
      );
      c.fillText(fmt(v, places), left - 7, y(v));
    }
    c.textAlign = "center";
    for (let t = 0; t <= 4; t++) c.fillText(t + " s", x(t), h - 7);
    const f = data.frames[idx];
    line(
      [
        [x(f.t), 7],
        [x(f.t), h - 20],
      ],
      "#839b97",
    );
    for (const [field, color] of columns) {
      c.setLineDash(field === "target" ? [5, 4] : []);
      line(
        data.frames.map((s) => [x(s.t), y(s[field])]),
        color,
        2,
      );
      c.setLineDash([]);
      c.beginPath();
      c.arc(x(f.t), y(f[field]), 4, 0, Math.PI * 2);
      c.fillStyle = color;
      c.fill();
      c.strokeStyle = "white";
      c.lineWidth = 1.5;
      c.stroke();
    }
  }
  function show(i) {
    idx = Math.max(0, Math.min(data.frames.length - 1, Math.round(i)));
    slider.value = idx;
    const f = data.frames[idx];
    $("time").textContent = fmt(f.t) + " s";
    $("target").textContent = fmt(f.target) + "°";
    $("actual").textContent = fmt(f.angle) + "°";
    $("error").textContent = fmt(f.target - f.angle) + "°";
    $("effort").textContent = fmt(f.effort, 3) + " N·m";
    $("previous").disabled = idx === 0;
    $("next").disabled = idx === data.frames.length - 1;
    const phase =
      f.t < 0.5
        ? "起始静止"
        : f.t < 1.5
          ? "转向目标"
          : f.t < 2.5
            ? "保持目标"
            : f.t < 3.5
              ? "返回初始角"
              : "等待稳定";
    $("reading").textContent =
      phase +
      "　·　角速度 " +
      fmt(f.velocity, 3) +
      " rad/s　·　角度误差 " +
      fmt(f.target - f.angle) +
      "°　·　每帧 20 ms";
    pose.show(idx, info.motor, jointLabel(data.joint));
    plots.forEach((p) => chart(...p));
  }
  function pause() {
    cancelAnimationFrame(animation);
    animation = 0;
    $("play").textContent = "播放";
  }
  function seek(i) {
    pause();
    show(i);
  }
  function play() {
    if (animation) {
      pause();
      return;
    }
    if (idx === data.frames.length - 1) show(0);
    $("play").textContent = "暂停";
    stamp = performance.now();
    let cursor = idx;
    function tick(now) {
      cursor += (Math.max(0, now - stamp) * Number($("rate").value)) / 20;
      stamp = now;
      if (Math.floor(cursor) !== idx) show(Math.floor(cursor));
      if (idx >= data.frames.length - 1) pause();
      else animation = requestAnimationFrame(tick);
    }
    animation = requestAnimationFrame(tick);
  }
  $("play").onclick = play;
  $("previous").onclick = () => seek(idx - 1);
  $("next").onclick = () => seek(idx + 1);
  $("middle").onclick = () => seek(100);
  $("start").onclick = () => seek(0);
  slider.oninput = () => seek(Number(slider.value));
  for (const [canvas, fields] of plots) {
    new ResizeObserver(() => chart(canvas, fields)).observe(canvas);
    function scrub(e) {
      const box = canvas.getBoundingClientRect();
      seek(
        ((e.clientX - box.left - left) / (box.width - left - right)) *
          (data.frames.length - 1),
      );
    }
    canvas.onpointerdown = (e) => {
      canvas.setPointerCapture(e.pointerId);
      scrub(e);
    };
    canvas.onpointermove = (e) => {
      if (canvas.hasPointerCapture(e.pointerId)) scrub(e);
    };
  }
  function range(changed) {
    const settings = data.joints[$("joint").value];
    const [lo, hi] = settings.range;
    const d = $("delta");
    d.min = lo;
    d.max = hi;
    if (changed) {
      const current = Number(d.value);
      if (current < lo || current > hi || !current)
        d.value = hi >= 10 || hi >= -lo ? Math.min(20, hi) : Math.max(-20, lo);
    }
    $("range").textContent =
      "初始 " + fmt(settings.rest, 1) + "° · 可调 " + lo + "° 至 " + hi + "°";
  }
  function display(record) {
    pause();
    data = record;
    info = record.joints[record.joint];
    $("loading").hidden = true;
    $("lab").hidden = false;
    $("download").hidden = false;
    $("settings").hidden = offline;
    document.title =
      data.label + " · " + jointLabel(data.joint) + " · 关节实验";
    $("machine").textContent = data.label;
    $("jointId").textContent =
      "电机 " +
      info.motor +
      " · " +
      (info.action == null ? "行走时保持姿态" : "行走动作 " + info.action);
    $("selected").textContent =
      jointLabel(data.joint) + "　" + signed(data.degrees) + "°";
    $("name").textContent = data.joint;
    if (!offline) {
      $("joint").replaceChildren(
        ...Object.keys(data.joints).map(
          (name) => new Option(jointLabel(name), name),
        ),
      );
      $("joint").value = data.joint;
      $("gain").value = data.gain;
      $("delta").value = data.degrees;
      range(false);
    }
    const axis = info.axis.map((v) => Number(v.toFixed(4))).join(", ");
    const summary = [
      ["局部轴", "[" + axis + "]"],
      ["限位", info.limits.map((v) => fmt(v, 1) + "°").join(" 至 ")],
      [
        "Kp",
        Number((info.kp * data.gain).toFixed(2)) + "（×" + data.gain + "）",
      ],
      ["Kd", Number(info.kd.toFixed(2))],
      [
        "力矩限幅",
        info.torque.map((v) => Number(v.toFixed(2))).join(" 至 ") + " N·m",
      ],
    ];
    $("info").replaceChildren(
      ...summary.map(([title, value]) => {
        const item = document.createElement("span"),
          b = document.createElement("b");
        b.textContent = value;
        item.append(title + " ", b);
        return item;
      }),
    );
    $("command").textContent =
      "./sim joint --robot " +
      robot +
      " --joint " +
      data.joint +
      " --degrees " +
      data.degrees +
      " --kp-scale " +
      data.gain;
    $("license").textContent = model.license;
    slider.max = data.frames.length - 1;
    pose.load(record, model);
    show(50);
    const side = data.joint.startsWith("left") ? "left" : "side";
    pose.preset(/pitch|knee|elbow/.test(data.joint) ? side : "angle");
  }
  function error(e) {
    $("loading").hidden = false;
    $("loading").dataset.error = "true";
    $("loading").textContent = e.message;
  }
  async function read(path, options = {}) {
    const response = await fetch(
      path + "?" + new URLSearchParams({ robot, ...options }),
    );
    if (!response.headers.get("content-type")?.includes("application/json"))
      throw Error("请检查机型与本地实验服务。");
    const payload = await response.json();
    if (!response.ok) throw Error(payload.error || "关节实验加载失败");
    return payload;
  }
  $("joint").onchange = () => range(true);
  $("settings").onsubmit = async (e) => {
    e.preventDefault();
    pause();
    if ($("compute").disabled) return;
    const options = {
      joint: $("joint").value,
      degrees: $("delta").value,
      gain: $("gain").value,
    };
    const fields = Array.from($("settings").elements);
    fields.forEach((el) => (el.disabled = true));
    $("compute").textContent = "计算中…";
    try {
      display(await read("/api/joint", options));
    } catch (e) {
      error(e);
    } finally {
      fields.forEach((el) => (el.disabled = false));
      $("compute").textContent = "重新仿真";
    }
  };
  $("download").onclick = () => {
    const url = URL.createObjectURL(
      new Blob([data.csv], { type: "text/csv;charset=utf-8" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download =
      robot +
      "-" +
      data.joint +
      "-" +
      data.degrees +
      "deg-kp" +
      data.gain +
      ".csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  };
  async function start() {
    if (offline) {
      model = init.model;
      display(init.record);
      return;
    }
    const [mesh, record] = await Promise.all([
      read("/api/replay/model"),
      read("/api/joint"),
    ]);
    model = mesh;
    display(record);
  }
  start().catch(error);
})();
