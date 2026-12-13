"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const report = JSON.parse($("data").textContent);
  if (!report) {
    $("empty").hidden = false;
    return;
  }
  $("report").hidden = false;
  const { results, trials } = report;
  $("intro").textContent =
    "策略为" + report.policy + "。" + $("intro").textContent;
  const labels = { physx: "PhysX", newton: "Newton / MJWarp" };
  const colors = ["#bb641d", "#08735a"];
  const fmt = (v, n = 3) => (Math.abs(v) < 0.5 * 10 ** -n ? 0 : v).toFixed(n);
  const dist = (r) => Math.hypot(r[1] - r[6], r[2] - r[7]);
  const yawGap = (r) => Math.abs(((r[4] - r[9] + 540) % 360) - 180);
  const range = (val) => val[0] + " ～ " + val[1];
  const chart = $("plot"),
    slider = $("tick");
  const readout = (id, text) => ($(id).textContent = text);
  const buttons = new Map();
  let row, points, pick;
  const count = results.filter((r) => r.passed).length;
  readout("overall", count + " / " + results.length + " 组通过");
  $("overall").classList.toggle("bad", count !== results.length);
  readout(
    "revision",
    report.label +
      "  ·  " +
      report.axes +
      " 轴  /  物理 500 Hz  /  控制 50 Hz  /  " +
      report.created +
      "  /  " +
      report.revision,
  );

  function select(d) {
    row = d;
    points = trials[d.backend][d.key];
    for (const [r, b] of buttons)
      b.setAttribute("aria-pressed", String(r === d));
    const name = labels[d.backend];
    readout("caseName", d.case.name + "  ·  " + name);
    readout(
      "cmd",
      "前进 " +
        fmt(d.case.speed, 2) +
        " · 左移 " +
        fmt(d.case.lateral || 0, 2) +
        " m/s · 转向 " +
        fmt(d.case.turn, 2) +
        " rad/s",
    );
    for (const id of ["failure", "fall"]) {
      $(id).hidden = d[id] == null;
      $(id).onclick = () => {
        $("metric").value =
          id === "fall" || d[id] < points.length - 1 ? "z" : "xy";
        seek(d[id]);
      };
    }
    slider.value = d.failure ?? points.length - 1;
    readout("headline", d.case.name + "的整段判定");
    readout("decision", d.passed ? "通过" : "待检查");
    $("decision").classList.toggle("bad", !d.passed);
    $("issues").hidden = !d.errors.length;
    $("issues").replaceChildren();
    for (const message of d.errors) {
      const li = document.createElement("li");
      li.textContent = message;
      $("issues").append(li);
    }
    $("rows").replaceChildren();
    function fields(values) {
      const tr = $("rows").insertRow();
      for (const value of values) tr.insertCell().textContent = value;
    }
    d.metrics.forEach((m, i) =>
      fields([
        i ? name : "MuJoCo",
        fmt(m.x),
        fmt(m.y),
        fmt(m.yaw, 2),
        fmt(m.z),
        fmt(m.min_z) + " / " + fmt(m.max_z),
        m.fall_s == null ? "未触发" : fmt(m.fall_s, 2) + " s",
      ]),
    );
    fields([
      "允许范围",
      range(d.case.x),
      range(d.case.y),
      range(d.case.yaw),
      range(d.height),
      range(d.height),
      "无跌倒",
    ]);
    readout(
      "limits",
      "终点平面差 " +
        fmt(d.gap_m) +
        " m，上限 " +
        d.case.gap_m +
        " m。航向差 " +
        fmt(d.gap_deg, 2) +
        "°，上限 " +
        d.case.gap_deg +
        "°。",
    );
    draw();
  }
  for (const backend of Object.keys(trials)) {
    const group = document.createElement("div");
    const title = document.createElement("h3");
    title.textContent = labels[backend];
    group.append(title);
    for (const d of results.filter((r) => r.backend === backend)) {
      const b = document.createElement("button");
      b.classList.toggle("fail", !d.passed);
      b.setAttribute(
        "aria-label",
        labels[backend] + " " + d.case.name + (d.passed ? " 通过" : " 待检查"),
      );
      b.append(d.case.name);
      for (const str of [fmt(d.gap_m) + " m", fmt(d.gap_deg, 2) + "°"]) {
        const s = document.createElement("span");
        s.textContent = str;
        b.append(s);
      }
      b.onclick = () => select(d);
      buttons.set(d, b);
      group.append(b);
    }
    $("cases").append(group);
  }
  const biggest = results.reduce((a, b) => (a.gap_m > b.gap_m ? a : b));
  readout(
    "largest",
    "终点相距最远的是 " +
      labels[biggest.backend] +
      " 的" +
      biggest.case.name +
      "，平面差 " +
      fmt(100 * biggest.gap_m, 1) +
      " cm。",
  );

  function draw() {
    const w = chart.clientWidth,
      h = chart.clientHeight;
    if (!w || !points) return;
    const scale = Math.min(2, window.devicePixelRatio || 1);
    chart.width = Math.round(w * scale);
    chart.height = Math.round(h * scale);
    const c = chart.getContext("2d");
    c.scale(scale, scale);
    const i = Number(slider.value),
      r = points[i],
      mode = $("metric").value;
    const xy = mode === "xy",
      single = mode === "gap";
    const metric = { x: 1, y: 2, z: 3, yaw: 4 }[mode];
    const series = (single ? [0] : [0, 5]).map((offset) =>
      points.map((p) => [
        xy ? p[1 + offset] : p[0],
        xy ? p[2 + offset] : single ? dist(p) : p[metric + offset],
      ]),
    );
    readout("second", single ? "平面差" : labels[row.backend]);
    $("first").hidden = single;
    const left = 50,
      top = 16,
      ww = w - left - 19,
      hh = h - top - 29;
    const xs = series.flat().map((p) => p[0]),
      ys = series.flat().map((p) => p[1]);
    const lowX = Math.min(0, ...xs),
      highX = Math.max(0, ...xs);
    const lowY = xy || single ? Math.min(0, ...ys) : Math.min(...ys);
    const highY = xy ? Math.max(0, ...ys) : Math.max(...ys);
    const midX = (lowX + highX) / 2,
      midY = (lowY + highY) / 2;
    const spanX = Math.max(0.035, highX - lowX),
      spanY = Math.max(0.01, highY - lowY);
    const unit = Math.min(ww / spanX, hh / spanY) * 0.83;
    const sx = xy ? unit : ww / spanX,
      sy = xy ? unit : (hh * 0.8) / spanY;
    const X = (x) => left + ww / 2 + (x - midX) * sx,
      Y = (y) => top + hh / 2 - (y - midY) * sy;
    function line(xa, ya, xb, yb, ink, width = 1) {
      c.fillStyle = c.strokeStyle = ink;
      c.beginPath();
      c.lineWidth = width;
      c.moveTo(xa, ya);
      c.lineTo(xb, yb);
      c.stroke();
    }
    function ticks(min, max, num) {
      const target = (max - min) / num;
      const power = 10 ** Math.floor(Math.log10(target));
      const step =
        power * ([1, 2, 2.5, 5, 10].find((n) => n * power >= target) || 10);
      const values = [];
      for (let n = Math.ceil(min / step); n * step <= max + 1e-10; n++)
        values.push(n * step);
      return values;
    }
    c.font = "11px system-ui";
    c.textAlign = "center";
    const xticks = xy
      ? ticks(midX - ww / (2 * sx), midX + ww / (2 * sx), ww / 62)
      : ww < 350
        ? [0, 2, 4, 6]
        : [0, 1, 2, 3, 4, 5, 6];
    for (const v of xticks) {
      line(X(v), top, X(v), top + hh, v === 0 ? "#b9cdc5" : "#e6eeeb");
      c.fillStyle = "#546a66";
      c.fillText(Number(fmt(v, 4)) + (xy ? "" : " s"), X(v), h - 9);
    }
    c.textAlign = "right";
    for (const v of ticks(
      midY - hh / (2 * sy),
      midY + hh / (2 * sy),
      hh / 30,
    )) {
      line(left, Y(v), left + ww, Y(v), v === 0 ? "#b9cdc5" : "#e6eeeb");
      c.fillStyle = "#546a66";
      c.fillText(Number(fmt(v, 4)).toString(), left - 7, Y(v) + 3);
    }
    if (xy) {
      c.fillStyle = "#45635c";
      c.fillText("Y", left - 8, 10);
      c.fillText("X", w - 1, h - 9);
    } else line(X(r[0]), top, X(r[0]), top + hh, "#294640", 1.25);
    c.lineCap = "round";
    c.lineJoin = "round";
    const coords = series.map((pts) => pts.map(([x, y]) => [X(x), Y(y)]));
    coords.forEach((pts, k) => {
      const ink = single ? colors[1] : colors[k];
      c.strokeStyle = ink;
      c.lineWidth = 2;
      c.beginPath();
      c.moveTo(...pts[0]);
      pts.forEach(([x, y], j) => {
        c.lineTo(x, y);
        if (j === i && xy) {
          c.stroke();
          c.globalAlpha = 0.28;
          c.beginPath();
          c.moveTo(x, y);
        }
      });
      c.stroke();
      c.globalAlpha = 1;
      const [x, y] = pts[i];
      if (xy) {
        const a = (r[4 + 5 * k] * Math.PI) / 180;
        line(x, y, x + Math.cos(a) * 17, y - Math.sin(a) * 17, ink, 2.6);
      }
      c.fillStyle = ink;
      c.strokeStyle = "#fff";
      c.lineWidth = 1.5;
      c.beginPath();
      if (k || single) c.arc(x, y, 5, 0, Math.PI * 2);
      else c.rect(x - 5, y - 5, 10, 10);
      c.fill();
      c.stroke();
    });
    pick = (x, y) => {
      if (!xy)
        return Math.max(
          0,
          Math.min(299, Math.round(((x - left) / ww) * 300) - 1),
        );
      let best = Infinity,
        n = 0;
      for (const curve of coords)
        curve.forEach(([px, py], j) => {
          const d = (px - x) ** 2 + (py - y) ** 2;
          if (d < best) {
            best = d;
            n = j;
          }
        });
      return n;
    };
    readout("time", fmt(r[0], 2) + " s");
    readout(
      "sample",
      "trace.csv 第 " +
        (row.csv_start + i) +
        " 行 · 第 " +
        (i + 1) +
        " 帧　|　基座高度 " +
        fmt(r[3]) +
        " / " +
        fmt(r[8]) +
        " m　·　向上分量 " +
        fmt(r[5]) +
        " / " +
        fmt(r[10]) +
        "（MuJoCo / " +
        labels[row.backend] +
        "）",
    );
    slider.setAttribute("aria-valuetext", fmt(r[0], 2) + " 秒");
    for (const [id, value] of [
      ["dx", Math.abs(r[1] - r[6])],
      ["dy", Math.abs(r[2] - r[7])],
      ["gap", dist(r)],
      ["yaw", yawGap(r)],
    ]) {
      const unit = document.createElement("small");
      unit.textContent = id === "yaw" ? "°" : " m";
      $(id).replaceChildren(fmt(value, id === "yaw" ? 2 : 3), unit);
    }
  }
  function seek(i) {
    slider.value = i;
    draw();
  }
  function scrub(e) {
    const box = chart.getBoundingClientRect();
    seek(pick(e.clientX - box.left, e.clientY - box.top));
  }
  chart.onpointerdown = (e) => {
    chart.setPointerCapture(e.pointerId);
    scrub(e);
  };
  chart.onpointermove = (e) => {
    if (chart.hasPointerCapture(e.pointerId)) scrub(e);
  };
  slider.oninput = draw;
  $("metric").onchange = draw;
  $("one").onclick = () => seek(49);
  $("three").onclick = () => seek(149);
  $("max").onclick = () =>
    seek(points.reduce((a, p, i) => (dist(p) > dist(points[a]) ? i : a), 0));
  $("end").onclick = () => seek(299);
  select(results.find((r) => !r.passed) || biggest);
  new ResizeObserver(draw).observe(chart);
})();
