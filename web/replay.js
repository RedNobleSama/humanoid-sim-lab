"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const offline = $("record") !== null;
  const pose = HumanoidPose();
  const robot = document.documentElement.dataset.robot;
  const chart = $("signals");
  const colors = ["#077b60", "#bc641e", "#5c61b1"];
  let data,
    labels,
    index,
    joint,
    model,
    key,
    animation,
    epoch = 0;
  let graph, x0, x1;
  const fmt = (v, n = 3) =>
    v == null ? "—" : (Math.abs(v) < 0.5 * 10 ** -n ? 0 : v).toFixed(n);
  function group(name) {
    if (name.startsWith("aahead")) return "头部";
    if (name.startsWith("waist")) return "腰部";
    const side = name.startsWith("left") ? "左" : "右";
    return side + (/hip|knee|ankle/.test(name) ? "腿" : "臂");
  }
  function fillJoints() {
    labels = data.names.map(jointLabel);
    const menu = $("joint");
    menu.replaceChildren();
    let section;
    data.names.forEach((name, i) => {
      const part = group(name);
      if (!section || section.label !== part) {
        section = document.createElement("optgroup");
        section.label = part;
        menu.append(section);
      }
      section.append(new Option(labels[i], String(i)));
    });
    menu.value = String(joint);
    $("jointName").textContent = data.names[joint];
  }
  function inspect() {
    pause();
    const f = data.frames[index];
    $("allTitle").textContent =
      data.names.length + " 轴读数  ·  " + fmt(f.t, 2) + " s";
    $("rows").replaceChildren();
    $("headTarget").hidden = $("headEffort").hidden = data.version === 1;
    data.names.forEach((name, i) => {
      const row = $("rows").insertRow();
      if (joint === i) row.className = "selected";
      const cell = row.insertCell();
      const button = document.createElement("button");
      button.textContent = labels[i];
      button.title = name;
      button.onclick = () => {
        $("all").close();
        selectJoint(i);
      };
      const code = document.createElement("code");
      code.textContent = name;
      cell.append(button, code);
      row.insertCell().textContent = fmt(f.q[i], 5);
      if (data.version > 1) {
        row.insertCell().textContent = f.active ? fmt(f.target[i], 5) : "关闭";
        row.insertCell().textContent = fmt(f.effort[i], 4);
      }
    });
    $("all").showModal();
    $("all").querySelector(".table").scrollTop = 0;
  }
  function selectJoint(i) {
    joint = i;
    $("joint").value = String(i);
    $("jointName").textContent = data.names[i];
    arrangeJumps();
    buildGraph();
    show(index);
  }
  function arrangeJumps() {
    const frames = data.frames;
    const right = data.names[joint].startsWith("right");
    const side = right ? 1 : 0,
      foot = right ? "右脚" : "左脚";
    const loaded = (f) => f.feet[side] > data.limit;
    const off = !frames[0].feet
      ? -1
      : frames.findIndex(
          (f, i) => i > 0 && loaded(frames[i - 1]) && !loaded(f),
        );
    const on = off < 0 ? -1 : frames.findIndex((f, i) => i > off && loaded(f));
    for (const [id, n, text] of [
      ["off", off, "卸载"],
      ["on", on, "再受力"],
    ]) {
      const btn = $(id);
      btn.hidden = n < 0;
      if (n >= 0) {
        btn.title = fmt(frames[n].t, 2) + " s";
        btn.textContent = foot + text;
        btn.onclick = () => seek(n);
      }
    }
    $("one").hidden = frames.length < 50;
    $("failure").hidden = data.failure == null;
    if (data.failure != null) {
      $("failure").textContent =
        "首次异常 " + fmt(frames[data.failure].t, 2) + " s";
      $("failure").onclick = () => seek(data.failure);
    }
    $("fall").hidden = data.fall == null;
    if (data.fall != null) {
      const time = fmt(frames[data.fall].t, 2);
      $("fall").textContent = "首次跌倒 " + time + " s";
      $("fall").onclick = () => seek(data.fall);
    }
    if (data.mission) {
      const m = data.mission;
      $("exercise").textContent =
        m.test === "loss"
          ? "选择「中断」和「零速」，观察当时的机身速度。反馈在「恢复」时重新发布，控制器应保持零速。延迟按墙钟计算，时间轴按仿真时间显示。"
          : "比较「零速」和「判定」两帧。前者是仿真收到停车指令的时刻，后者是节点评估终点的时刻。两次前向读数之差就是停车期间继续移动的距离。";
    } else if (data.failure != null) {
      const gap = data.fall == null ? null : data.fall - data.failure;
      $("exercise").textContent =
        "首次异常时，" +
        data.failureReason +
        "。" +
        (gap == null
          ? "全程没有跌倒。对照终点和全程高度判据，看看哪一项未通过。"
          : gap === 0
            ? "这一帧也触发了跌倒判据。用左方向键回看之前的姿态。"
            : "再过 " +
              gap +
              " 帧（" +
              fmt(gap * 0.02, 2) +
              " s）触发跌倒判据。点两个按钮对比姿态。");
    } else if (data.version === 1) {
      $("exercise").textContent =
        "对比第 1 秒和末帧的世界 X。用「全部 " +
        data.names.length +
        " 轴」查看两膝的弯曲角度。";
    } else if (data.fall != null && frames[0].active) {
      $("exercise").textContent =
        "点「首次跌倒」，用左方向键回退几帧。基座高度低于 " +
        data.layout.fallHeight.toFixed(2) +
        " m，或机身向上轴的竖直分量小于 0.5，就判定为跌倒。对照目标角与实测角，看看偏差何时开始变大。";
    } else if (!frames[0].feet) {
      $("exercise").textContent =
        "对比目标角与实测角，观察力矩如何随跟踪误差变化。";
    } else if (!frames[0].active) {
      $("exercise").textContent =
        "拖到首次跌倒的前后几帧，观察基座高度。电机力矩始终为零，为什么脚下仍可能出现接触力？";
    } else if (off >= 0 && on >= 0) {
      $("exercise").textContent =
        "点「" +
        foot +
        "卸载」，再点「" +
        foot +
        "再受力」。从 " +
        fmt(frames[off].t, 2) +
        " 到 " +
        fmt(frames[on].t, 2) +
        " s，看看这侧膝关节如何弯曲、另一只脚承担了多少力。";
    } else {
      $("exercise").textContent =
        "对比两只脚变为受力状态后的读数。观察膝关节目标与力矩，判断站立时电机是否仍在调节。";
    }
  }

  // 曲线和接触带共用同一个采样索引。离屏缓存保存静态曲线，拖动只更新游标。
  function buildGraph() {
    if (!data || !chart.clientWidth) return;
    const w = chart.clientWidth,
      h = chart.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const layer = document.createElement("canvas");
    layer.width = chart.width = Math.round(w * dpr);
    layer.height = chart.height = Math.round(h * dpr);
    const c = layer.getContext("2d");
    c.scale(dpr, dpr);
    const frames = data.frames,
      n = frames.length;
    x0 = 49;
    x1 = w - 17;
    const x = (i) => x0 + (x1 - x0) * (n === 1 ? 0.5 : i / (n - 1));
    const signals = data.version > 1;
    const axis = h - 18;
    const bottom = frames[0].feet ? axis - 49 : axis - 7;
    const markers = [];
    c.font = "11px system-ui";
    c.lineWidth = 1;
    c.textAlign = "center";
    c.fillStyle = "#58736f";
    let intervals = Math.min(
      n - 1,
      Math.max(2, Math.min(6, Math.floor(w / 78))),
    );
    // 尽量让坐标轴落在整秒或整分秒。首帧始终在 0.02 s。
    for (let k = intervals; k >= 3; k--) {
      if (n % k === 0) {
        intervals = k;
        break;
      }
    }
    for (let j = 0; j <= intervals; j++) {
      const i = j === 0 ? 0 : Math.max(j, Math.round((j * n) / intervals) - 1);
      const time = frames[i].t;
      const label = Number(time.toFixed(2)) + "s";
      c.fillText(
        label,
        Math.min(w - c.measureText(label).width / 2, x(i)),
        h - 3,
      );
      c.fillStyle = "#ebf0ef";
      c.fillRect(x(i), 8, 1, axis - 2);
      c.fillStyle = "#58736f";
    }
    function lane(top, base, series) {
      let low = Infinity,
        high = -Infinity;
      for (const { values } of series)
        for (const v of values) {
          if (v == null) continue;
          low = Math.min(low, v);
          high = Math.max(high, v);
        }
      const pad = Math.max(
        (high - low) * 0.1,
        base === bottom && signals ? 0.1 : 0.005,
      );
      low -= pad;
      high += pad;
      const y = (v) => top + ((base - top) * (high - v)) / (high - low);
      c.textAlign = "right";
      for (const value of [high, (high + low) / 2, low]) {
        c.fillStyle = "#e2ebe8";
        c.fillRect(x0, y(value), x1 - x0, 1);
        c.fillStyle = "#5e746f";
        c.fillText(
          fmt(value, high - low < 0.1 ? 3 : high - low < 5 ? 2 : 1),
          x0 - 7,
          y(value) + 4,
        );
      }
      if (low < 0 && high > 0) {
        c.fillStyle = "#b7cbc6";
        c.fillRect(x0, y(0), x1 - x0, 1);
      }
      for (const { values, color, dash } of series) {
        c.strokeStyle = color;
        c.lineWidth = 1.9;
        c.setLineDash(dash ? [5, 3] : []);
        c.beginPath();
        let start = true;
        values.forEach((v, i) => {
          if (v == null) {
            start = true;
            return;
          }
          if (start) c.moveTo(x(i), y(v));
          else c.lineTo(x(i), y(v));
          start = false;
        });
        c.stroke();
        c.setLineDash([]);
        markers.push({ values, color, y });
      }
    }
    const first = signals ? Math.round(bottom * 0.52) : bottom;
    lane(12, first, [
      { values: frames.map((f) => f.q[joint]), color: colors[0] },
      ...(signals
        ? [
            {
              values: frames.map((f) => f.target?.[joint]),
              color: colors[1],
              dash: true,
            },
          ]
        : []),
    ]);
    if (signals) {
      lane(first + 22, bottom, [
        { values: frames.map((f) => f.effort[joint]), color: colors[2] },
      ]);
    }
    if (frames[0].feet) {
      for (let side = 0; side < 2; side++) {
        const top = bottom + 14 + side * 17;
        c.textAlign = "right";
        c.fillStyle = "#465c59";
        c.fillText(side ? "右脚" : "左脚", x0 - 7, top + 9);
        c.fillStyle = "#edf2f1";
        c.fillRect(x0, top, x1 - x0, 10);
        c.fillStyle = side ? "#4b85b8" : "#2d977f";
        let first = -1;
        for (let i = 0; i <= n; i++) {
          if (i < n && frames[i].feet[side] > data.limit) {
            if (first < 0) first = i;
          } else if (first >= 0) {
            const a = first === 0 ? x0 : x(first - 0.5),
              b = i === n ? x1 : x(i - 0.5);
            c.fillRect(a, top, Math.max(0.5, b - a), 10);
            first = -1;
          }
        }
      }
    }
    graph = { x, dpr, layer, markers, axis };
  }
  function drawGraph(i) {
    if (!graph) return;
    const { layer, x, dpr, markers, axis } = graph;
    const c = chart.getContext("2d");
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, chart.width, chart.height);
    c.drawImage(layer, 0, 0);
    c.scale(dpr, dpr);
    c.fillStyle = "#143c39";
    c.fillRect(x(i) - 0.7, 4, 1.4, axis - 4);
    for (const { values, y, color } of markers) {
      if (values[i] == null) continue;
      c.strokeStyle = "white";
      c.lineWidth = 1.5;
      c.fillStyle = color;
      c.beginPath();
      c.arc(x(i), y(values[i]), 4, 0, Math.PI * 2);
      c.fill();
      c.stroke();
    }
  }
  function missionPanel() {
    const m = data.mission;
    $("mission").hidden = !m;
    if (!m) return;
    const loss = m.test === "loss";
    const labels = {
      start: "起步",
      slow: "减速",
      zero: "零速",
      loss: "中断",
      restore: "恢复",
      judged: "判定",
    };
    $("goalState").textContent = loss
      ? "反馈中断 · " +
        (m.zero_delay_s == null
          ? "未收到零指令"
          : fmt(m.zero_delay_s, 3) + " s 后收到零速")
      : "终点误差 " +
        fmt(100 * m.error_m, 2) +
        " cm · " +
        (m.status === "reached" ? "已到达" : m.status);
    const times = { ...m.events_s };
    if (!loss && m.last_odom_s != null) times.judged = m.last_odom_s;
    $("events").replaceChildren();
    for (const [name, time] of Object.entries(times).sort(
      (a, b) => a[1] - b[1],
    )) {
      const n = data.frames.findIndex((f) => Math.abs(f.t - time) < 1e-6);
      if (n < 0) continue;
      const button = document.createElement("button");
      button.textContent = labels[name];
      button.title = fmt(time, 2) + " s";
      button.dataset.tick = n;
      button.onclick = () => seek(n);
      $("events").append(button);
    }
  }
  function showMission(f) {
    const m = data.mission;
    if (!m) return;
    let text = "等待站定";
    if (m.origin_xy_yaw && f.t >= m.start_s - 1e-8) {
      const [x, y, a] = m.origin_xy_yaw,
        dx = f.position[0] - x,
        dy = f.position[1] - y;
      const progress = dx * Math.cos(a) + dy * Math.sin(a);
      const lateral = -dx * Math.sin(a) + dy * Math.cos(a);
      text = "前进 " + fmt(progress) + " m　侧移 " + fmt(lateral) + " m";
    }
    $("progress").textContent = text + "　指令 " + fmt(f.cmd[0], 2) + " m/s";
    for (const button of $("events").children) {
      button.setAttribute(
        "aria-pressed",
        String(Number(button.dataset.tick) === index),
      );
    }
  }
  function show(i) {
    index = Math.max(0, Math.min(i, data.frames.length - 1));
    const f = data.frames[index];
    $("time").textContent = fmt(f.t, 2) + " s";
    $("frame").value = index;
    $("frame").setAttribute("aria-valuetext", fmt(f.t, 2) + " 秒");
    $("count").textContent = index + 1 + " / " + data.frames.length + " 帧";
    $("prev").disabled = $("first").disabled = index === 0;
    $("next").disabled = $("last").disabled = index === data.frames.length - 1;
    $("actual").textContent = fmt(f.q[joint], 4);
    if (data.version > 1) {
      $("target").textContent = f.active ? fmt(f.target[joint], 4) : "已关闭";
      $("effort").textContent = fmt(f.effort[joint], 2);
    }
    if (f.feet) {
      const loaded = f.feet.map((n) => n > data.limit);
      for (const [side, id] of ["left", "right"].entries()) {
        $(id).textContent =
          (side ? "右脚 " : "左脚 ") + fmt(f.feet[side], 1) + " N";
        $(id).classList.toggle("loaded", loaded[side]);
      }
      $("phase").textContent = [
        "双脚未达阈值",
        "左脚受力",
        "右脚受力",
        "双脚受力",
      ][Number(loaded[0]) + 2 * Number(loaded[1])];
    }
    for (const [n, id] of ["x", "y", "z", "vx"].entries()) {
      const label = document.createElement("small");
      label.textContent = n < 3 ? " m" : " m/s";
      $(id).replaceChildren(fmt(n < 3 ? f.position[n] : f.velocity[0]), label);
    }
    const line = (title, v) =>
      title + "   " + v.map((x) => fmt(x, 5)).join("   ");
    $("base").textContent = [
      line("基座 XYZ (m)", f.position),
      ...(f.quat ? [line("朝向 wxyz", f.quat)] : []),
      line("机身线速度 (m/s)", f.velocity),
      line("指令 vx, vy (m/s), wz (rad/s)", f.cmd),
    ].join("\n");
    showMission(f);
    pose.show(index, joint, labels[joint]);
    drawGraph(index);
  }
  function pause() {
    cancelAnimationFrame(animation);
    animation = null;
    $("play").classList.remove("running");
    $("play").textContent = "播放";
  }
  function seek(i) {
    pause();
    show(i);
  }
  function play() {
    if (animation != null) {
      pause();
      return;
    }
    if (index === data.frames.length - 1) show(0);
    const start = performance.now(),
      i = index,
      scale = Number($("speed").value);
    $("play").textContent = "暂停";
    $("play").classList.add("running");
    function tick(now) {
      const pos = i + Math.floor((Math.max(now - start, 0) * scale) / 20);
      if (pos !== index) show(pos);
      if (index === data.frames.length - 1) pause();
      else animation = requestAnimationFrame(tick);
    }
    animation = requestAnimationFrame(tick);
  }
  function scrub(e) {
    if (!graph) return;
    const px = e.clientX - chart.getBoundingClientRect().left;
    seek(Math.round(((px - x0) / (x1 - x0)) * (data.frames.length - 1)));
  }
  async function get(path) {
    const response = await fetch(
      "/api/replay/" + encodeURIComponent(path) + "?robot=" + robot,
    );
    const record = await response.json();
    if (!response.ok) throw Error(record.error || "数据读取失败");
    return record;
  }
  function error(exc) {
    $("notice").textContent = "无法打开回放。" + exc.message;
    $("notice").hidden = false;
    $("notice").className = "error";
  }
  async function load(which) {
    pause();
    const request = ++epoch;
    $("content").hidden = true;
    $("notice").hidden = false;
    $("notice").className = "";
    $("notice").textContent = "正在读取姿态和关节记录…";
    try {
      const record = offline
        ? JSON.parse($("record").textContent)
        : await get(which);
      if (request !== epoch) return;
      if (record.poses && !model)
        model = offline
          ? JSON.parse($("model").textContent)
          : await get("model");
      if (request !== epoch) return;
      if (record.robot !== robot || (record.poses && model.robot !== robot)) {
        throw Error("姿态与显示模型的机型不匹配");
      }
      key = which;
      data = record;
      joint = data.joint;
      index = data.index;
      $("title").textContent = data.title;
      const f = data.frames[0];
      $("spec").textContent =
        "v" +
        data.version +
        "　·　50 Hz　·　" +
        fmt(data.frames.at(-1).t, 2) +
        " s　·　" +
        (f.active === false
          ? "电机关闭"
          : data.frames.some((g) => g.cmd.some((v, i) => v !== f.cmd[i]))
            ? "变速指令"
            : "前向 " + fmt(f.cmd[0], 2) + " m/s");
      const menu = $("archive");
      if (
        which.startsWith("stress-") &&
        !Array.from(menu.options).some((o) => o.value === which)
      ) {
        menu.add(new Option(data.title, which));
        menu.disabled = false;
      }
      menu.value =
        which.startsWith("stress-") ||
        which.includes("-walk-") ||
        ["first", "student"].includes(which)
          ? which
          : "";
      for (const b of document.querySelectorAll("[data-key]"))
        b.setAttribute("aria-pressed", String(b.dataset.key === key));
      const legacy = data.version === 1;
      const backend = f.backend;
      $("engine").textContent =
        backend === "physx"
          ? "独立 PhysX"
          : backend === "newton"
            ? "Newton / MJWarp"
            : "MuJoCo";
      for (const id of ["targetCol", "effortCol", "license"])
        $(id).hidden = legacy;
      for (const id of ["method", "controlNote", "feet"])
        $(id).hidden = !f.feet;
      $("noForces").hidden = $("labMethod").hidden = !backend;
      chart.setAttribute(
        "aria-label",
        legacy
          ? "实测关节角曲线，可拖动定位"
          : backend
            ? "实测角、目标角和力矩，可拖动定位"
            : "实测角、目标角、力矩和双脚接触区间，可拖动定位",
      );
      $("terms").textContent = legacy ? "" : model.license;
      $("legacy").hidden = !legacy;
      $("recordHelp").hidden = offline;
      $("frame").max = data.frames.length - 1;
      $("play").disabled = data.frames.length === 1;
      $("notice").hidden = true;
      $("content").hidden = false;
      pose.load(data, model);
      missionPanel();
      fillJoints();
      selectJoint(joint);
      if (!offline && location.hash !== "#" + which)
        history.replaceState(null, "", "#" + which);
    } catch (exc) {
      if (request === epoch) error(exc);
    }
  }
  async function init() {
    if (offline) {
      await load("offline");
      return;
    }
    const entries = await get("catalog");
    const menu = $("archive");
    menu.options[0].textContent = entries.length
      ? "本地归档（" + entries.length + "）"
      : "暂无归档 · ./sim record walk --robot " + robot;
    menu.disabled = !entries.length;
    for (const { key, label } of entries)
      menu.add(new Option(label + "　" + key, key));
    $("sources").hidden = false;
    menu.onchange = () => load(menu.value || "walk");
    const samples = [...document.querySelectorAll("[data-key]")];
    for (const item of samples) item.onclick = () => load(item.dataset.key);
    const keys = new Set([
      ...entries.map((e) => e.key),
      ...samples.map((b) => b.dataset.key),
    ]);
    function fromURL() {
      const wanted = location.hash.slice(1);
      if (
        wanted &&
        !keys.has(wanted) &&
        !/^stress-[a-z0-9]+-(student|expert)(-\d{8}-\d{6}-[a-f0-9]{6})?$/.test(
          wanted,
        )
      ) {
        pause();
        epoch++;
        $("content").hidden = true;
        return error(new Error("找不到该记录，请从本地归档或样例中选择。"));
      }
      return load(
        wanted || entries.find((e) => e.key.includes("-walk-"))?.key || "walk",
      );
    }
    window.addEventListener("hashchange", fromURL);
    await fromURL();
  }
  $("joint").onchange = (e) => selectJoint(Number(e.target.value));
  $("inspect").onclick = inspect;
  $("play").onclick = play;
  $("speed").onchange = () => {
    if (animation != null) {
      pause();
      play();
    }
  };
  $("frame").oninput = (e) => seek(Number(e.target.value));
  $("prev").onclick = () => seek(index - 1);
  $("next").onclick = () => seek(index + 1);
  $("first").onclick = () => seek(0);
  $("last").onclick = () => seek(data.frames.length - 1);
  $("one").onclick = () => seek(49);
  chart.onpointerdown = (e) => {
    chart.setPointerCapture(e.pointerId);
    scrub(e);
  };
  chart.onpointermove = (e) => {
    if (chart.hasPointerCapture(e.pointerId)) scrub(e);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  document.addEventListener("keydown", (e) => {
    if (
      !data ||
      $("content").hidden ||
      $("all").open ||
      e.altKey ||
      e.metaKey ||
      e.ctrlKey
    )
      return;
    if (
      e.target.matches("input,select,textarea") ||
      (e.code === "Space" && e.target.matches("button,a"))
    )
      return;
    if (e.code === "Space") {
      e.preventDefault();
      if (!e.repeat) play();
    }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      seek(index + (e.key === "ArrowLeft" ? -1 : 1));
    }
  });
  new ResizeObserver(() => {
    if (data && !$("content").hidden) {
      buildGraph();
      drawGraph(index);
    }
  }).observe(chart);
  init().catch(error);
})();
