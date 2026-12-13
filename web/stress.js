"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const data = JSON.parse($("data").textContent);
  if (!data) {
    $("empty").hidden = false;
    return;
  }
  $("report").hidden = false;
  const who = ["expert", "student"],
    names = ["宇树专家", "学生策略"],
    seed = $("seed");
  const fmt = (v) => Number(v).toFixed(3);
  const make = (tag, text, cls = "") => {
    const a = document.createElement(tag);
    a.textContent = text;
    a.className = cls;
    return a;
  };
  let chosen = data.cases.find((c) => c.case === "act40") || data.cases[0];
  const info = {
    base: "标准摩擦与骨盆质量，无额外延迟。所有工况都复用相同种子的关节偏移，范围为 ±0.015 rad。",
    grip: "同时改变地面与足底的滑动摩擦，并从接触数据中验证实际生效的值。",
    mass: "只改变骨盆刚体的密度。它原本重 3.813 kg，质量和转动惯量按相同比例变化。",
    cmd: "速度命令先保持零，延迟结束后切换到 0.50 m/s。计时仍从第一步开始。",
    act: "动作排队后才交给关节 PD。每延迟 20 ms，多等待一次控制周期。启动时保持默认姿态。",
  };
  function detail() {
    const s = Number(seed.value);
    $("pair").replaceChildren();
    $("title").textContent = chosen.label;
    $("explain").textContent = info[chosen.case.replace(/[0-9]+$/, "")];
    for (let n = 0; n < 2; n++) {
      const whoKey = who[n];
      const r = chosen.trials[whoKey].find((row) => row.seed === s);
      const line = make("div", "", "line");
      const status =
        r.fall_s != null
          ? Number(r.fall_s).toFixed(2) + " s 跌倒"
          : r.passed
            ? "通过"
            : "未通过，未跌倒";
      line.append(make("h3", names[n]), make("b", status));
      const values = make(
        "p",
        "X " + fmt(r.x) + " m　Y " + fmt(r.y) + " m　航向 " + Number(r.yaw).toFixed(1) + "°",
      );
      const note = make(
        "p",
        "最低骨盆 " + fmt(r.min_z) + " m，速度误差 " + fmt(r.speed_error) + " m/s",
      );
      $("pair").append(line, values, note);
      if (r.errors.length) $("pair").append(make("p", r.errors[0]));
      $(whoKey).href = "/replay#stress-" + chosen.case + "-" + whoKey + "-" + data.id;
    }
    $("links").style.display = s === chosen.seed ? "" : "none";
    $("note").textContent =
      "代表性样本为种子 " + chosen.seed + "。优先选最早跌倒的一对。可用下方命令复测当前种子。";
    $("command").textContent =
      "./sim stress --repeat " + data.id + " --case " + chosen.case + " --seed " + s;
  }
  function select(c) {
    chosen = c;
    seed.value = c.seed;
    for (const button of $("cases").children)
      button.setAttribute("aria-pressed", String(button.dataset.id === c.case));
    detail();
  }
  function table() {
    const key = $("metric").value;
    const discrete = ["falls", "passes"].includes(key);
    const max = discrete
      ? data.seeds.length
      : Math.max(0.001, ...data.cases.flatMap((c) => who.map((p) => c[p][key])));
    $("cases").replaceChildren();
    for (const c of data.cases) {
      const button = make("button", c.label);
      button.dataset.id = c.case;
      button.setAttribute("aria-pressed", String(c.case === chosen.case));
      for (const name of who) {
        const val = c[name][key],
          span = make("span", "");
        const meter = make("meter", "");
        meter.max = max;
        meter.value = val;
        meter.setAttribute("aria-hidden", "true");
        span.append(meter, make("b", discrete ? val + "/8" : fmt(val)));
        button.append(span);
      }
      button.onclick = () => select(c);
      $("cases").append(button);
    }
  }
  data.seeds.forEach((s) => seed.add(new Option("种子 " + s, s)));
  seed.onchange = detail;
  $("metric").onchange = table;
  $("revision").textContent = "MuJoCo　/　学生策略 " + data.student + "　/　实验 " + data.id;
  table();
  select(chosen);
})();
