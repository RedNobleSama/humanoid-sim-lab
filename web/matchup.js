"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const { runs, models, choices, origin } = JSON.parse(
    $("measurements").textContent,
  );
  if (choices && Object.keys(choices).length > 1) {
    const pair = [$("left"), $("right")];
    $("origin").value = origin;
    pair.forEach((select, i) => {
      for (const [id, label] of Object.entries(choices)) {
        select.add(new Option(label, id));
      }
      select.value = runs[0].records[i].robot;
    });
    let last = pair.map((select) => select.value);
    pair.forEach((select, i) => {
      select.onchange = () => {
        const other = pair[1 - i];
        if (other.value === select.value) other.value = last[i];
        last = pair.map((field) => field.value);
      };
    });
    $("compare").hidden = false;
    $("compare").onsubmit = () => {
      $("loading").textContent = "正在运行独立的 6 秒行走实验…";
      $("loading").hidden = false;
    };
  }
  const screens = [],
    colors = ["#056d56", "#3466b8"];
  const clock = $("frame"),
    plot = $("paths");
  const number = (v, n = 3) =>
    (Math.abs(v) < 0.5 * 10 ** -n ? 0 : v).toFixed(n);
  let run,
    index = 0,
    animation,
    end,
    interval;
  async function prepare(record) {
    const key = record.robot;
    let model = models?.[key];
    if (!model) {
      const response = await fetch(
        "/api/replay/model?robot=" + encodeURIComponent(key),
      );
      if (!response.ok)
        throw Error("请在项目目录执行 ./sim setup 并重新启动实验台。");
      model = await response.json();
    }
    const block = $("machine").content.cloneNode(true);
    const byId = (field) => $(key + "-" + field);
    for (const el of block.querySelectorAll("[data-field]"))
      el.id = key + "-" + el.dataset.field;
    $("machines").append(block);
    byId("title").textContent = record.label;
    byId("spec").textContent =
      record.axes + " 轴 · " + record.actions + " 维动作";
    byId("view").setAttribute("aria-label", record.label + " 的相机视角");
    const legend = document.createElement("span");
    legend.textContent = record.label;
    $("legend").append(legend);
    const license = document.createElement("pre");
    license.textContent = record.label + " · " + model.license;
    $("licenses").append(license);
    screens.push({ byId, model, pose: HumanoidPose(key + "-") });
  }

  function draw() {
    if (!run || !plot.clientWidth) return;
    const w = plot.clientWidth,
      h = plot.clientHeight,
      dpr = Math.min(2, devicePixelRatio || 1);
    if (
      plot.width !== Math.round(w * dpr) ||
      plot.height !== Math.round(h * dpr)
    ) {
      plot.width = Math.round(w * dpr);
      plot.height = Math.round(h * dpr);
    }
    const c = plot.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    const series = run.records.map((r) => r.frames.map((f) => f.x));
    const stamps = run.records[0].frames.map((f) => f.t);
    const max = stamps.at(-1);
    const ref = stamps.map((t) => run.speed * t);
    const all = series.flat().concat(ref, 0);
    const lo = Math.min(...all),
      hi = Math.max(...all);
    const low = lo < -0.025 ? Math.floor(lo * 10) / 10 : Math.min(0, lo);
    const high = Math.max(low + 0.1, Math.ceil(hi * 10) / 10);
    const x = (t) => 42 + ((w - 64) * t) / max,
      y = (v) => h - 25 - ((h - 39) * (v - low)) / (high - low);
    function line(points, color, width = 1) {
      c.strokeStyle = color;
      c.lineWidth = width;
      c.beginPath();
      for (const [px, py] of points) c.lineTo(px, py);
      c.stroke();
    }
    c.fillStyle = "#4d6761";
    c.textAlign = "right";
    c.font = "12px system-ui";
    for (let n = 0; n <= 3; n++) {
      const v = low + ((high - low) * n) / 3;
      line(
        [
          [42, y(v)],
          [w - 22, y(v)],
        ],
        "#dfebe8",
      );
      c.fillText(number(v, high - low < 1 ? 2 : 1), 36, y(v) + 4);
    }
    c.textAlign = "center";
    for (let n = 0; n <= 6; n += w < 440 ? 2 : 1)
      c.fillText(n + " s", x(n), h - 5);
    c.setLineDash([6, 4]);
    line(
      [
        [x(0), y(0)],
        [x(max), y(max * run.speed)],
      ],
      "#768c89",
      1.5,
    );
    c.setLineDash([]);
    line(
      [
        [x(stamps[index]), 7],
        [x(stamps[index]), h - 22],
      ],
      "#728284",
    );
    series.forEach((points, k) => {
      line(
        points.map((v, i) => [x(stamps[i]), y(v)]),
        colors[k],
        2,
      );
      const a = x(stamps[index]),
        b = y(points[index]);
      c.fillStyle = colors[k];
      c.strokeStyle = "white";
      c.lineWidth = 1.5;
      c.beginPath();
      if (k === 0) c.arc(a, b, 5, 0, 2 * Math.PI);
      else c.rect(a - 4, b - 4, 8, 8);
      c.fill();
      c.stroke();
    });
  }

  function show(i) {
    index = Math.min(end, Math.max(0, i));
    clock.value = String(index);
    const t = run.records[0].frames[index].t;
    $("time").textContent = number(t, 2) + " s";
    $("previous").disabled = index === 0;
    $("next").disabled = index === end;
    screens.forEach(({ byId, pose }, k) => {
      const record = run.records[k],
        f = record.frames[index];
      pose.show(index, record.joint, "左膝");
      for (const name of ["x", "y", "knee"])
        byId(name).textContent =
          number(f[name]) + (name === "knee" ? " rad" : " m");
      const contact = f.feet.map((n) => n > record.limit);
      byId("left").textContent = "左脚 " + number(f.feet[0], 1) + " N";
      byId("right").textContent = "右脚 " + number(f.feet[1], 1) + " N";
      byId("support").textContent =
        record.fall != null && index >= record.fall
          ? "已跌倒"
          : contact[0]
            ? contact[1]
              ? "双脚受力"
              : "左脚受力"
            : contact[1]
              ? "右脚受力"
              : "双脚卸载";
    });
    const [a, b] = run.records.map((r) => r.frames[index].x);
    $("reading").textContent =
      "此时参考位移 " +
      number(t * run.speed) +
      " m，两台机器人的实测 X 相差 " +
      number(Math.abs(a - b)) +
      " m。" +
      (run.speed === 0.3
        ? "比较第 1 秒和末帧，哪台还在持续迈步？"
        : "再看侧移 Y，比较它们偏离直线的方向。");
    draw();
  }
  function stop() {
    cancelAnimationFrame(animation);
    animation = null;
    $("play").textContent = "播放";
  }
  function choose(i) {
    stop();
    run = runs[i];
    const frames = run.records[0].frames;
    end = frames.length - 1;
    interval = frames[1].t - frames[0].t;
    clock.max = String(end);
    Array.from($("speeds").children).forEach((el, k) =>
      el.setAttribute("aria-pressed", String(i === k)),
    );
    screens.forEach(({ pose, model }, k) => pose.load(run.records[k], model));
    show(index);
  }
  function seek(i) {
    stop();
    show(i);
  }
  function play() {
    if (animation) return stop();
    if (index === end) show(0);
    const start = performance.now(),
      initial = index,
      scale = Number($("rate").value);
    $("play").textContent = "暂停";
    const tick = (now) => {
      const next =
        initial +
        Math.floor((Math.max(0, now - start) * scale) / (1000 * interval));
      if (next !== index) show(next);
      if (index === end) stop();
      else animation = requestAnimationFrame(tick);
    };
    animation = requestAnimationFrame(tick);
  }
  async function main() {
    for (const record of runs[0].records) await prepare(record);
    runs.forEach((item, i) => {
      const button = document.createElement("button");
      button.textContent = number(item.speed, 2) + " m/s";
      button.onclick = () => choose(i);
      $("speeds").append(button);
    });
    $("loading").hidden = true;
    $("lab").hidden = false;
    index = runs[0].records[0].frames.findIndex((f) => f.t >= 1);
    choose(
      Math.max(
        0,
        runs.findIndex((r) => r.speed === 0.5),
      ),
    );
    $("play").onclick = play;
    $("rate").onchange = () => {
      if (animation) {
        stop();
        play();
      }
    };
    $("previous").onclick = () => seek(index - 1);
    $("next").onclick = () => seek(index + 1);
    $("one").onclick = () => seek(Math.round(1 / interval) - 1);
    $("last").onclick = () => seek(end);
    clock.oninput = () => seek(Number(clock.value));
    const scrub = (e) => {
      const ratio =
        (e.clientX - plot.getBoundingClientRect().left - 42) /
        (plot.clientWidth - 64);
      seek(Math.round(ratio * (end + 1)) - 1);
    };
    plot.onpointerdown = (e) => {
      plot.setPointerCapture(e.pointerId);
      scrub(e);
    };
    plot.onpointermove = (e) => {
      if (plot.hasPointerCapture(e.pointerId)) scrub(e);
    };
    new ResizeObserver(draw).observe(plot);
  }
  main().catch((err) => {
    $("loading").textContent = "无法打开双机对照。" + err.message;
    $("loading").hidden = false;
    $("lab").hidden = true;
  });
})();
