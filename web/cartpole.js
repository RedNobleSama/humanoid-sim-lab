"use strict";
(() => {
  const by = (id) => document.getElementById(id);
  const { groups, seeds, batch, hz, limit } = JSON.parse(by("data").textContent);
  const colors = ["#a85521", "#256299", "#057659"];
  const label = (g) => (g.iterations ? g.iterations + " 轮" : "未训练");
  const score = (v, places = 4) => v.toFixed(places);
  const sign = (v) => (v >= 0 ? "+" : "") + score(v);
  const pair = (o, n) => score(o.mean, n) + " ± " + score(o.std, n);
  const dot = (i) => '<span style="background:' + colors[i] + '"></span>';
  const line = (a, b) => '<div class="line">' + a + "<b>" + b + "</b></div>";
  by("stats").innerHTML = groups
    .map(
      (g, i) =>
        "<section><h2>" +
        dot(i) +
        label(g) +
        '</h2><div class="number">' +
        score(g.return.mean) +
        " <small>± " +
        score(g.return.std) +
        " 回报</small></div>" +
        line("回合步数", pair(g.steps, 1)) +
        line("未越界", g.completed + " / " + g.episodes) +
        line("直立占比", score(100 * g.upright.mean, 2) + "%") +
        "</section>",
    )
    .join("");
  const last = groups.at(-1),
    prior = groups.at(-2);
  const cmp = label(last) + " 相对" + label(prior);
  by("delta").textContent =
    cmp +
    "，平均回报变化 " +
    sign(last.delta.mean) +
    "。其中 " +
    last.delta.better +
    " 个回合更高，" +
    last.delta.worse +
    " 个更低，" +
    last.delta.equal +
    " 个相同。";
  by("guide").textContent = "按" + cmp + "的回报差选择回合。曲线断开表示这一局已结束。";
  const pick = by("pick"),
    tick = by("tick"),
    plot = by("plot");
  const deltas = last.curves.map((c, i) => {
    pick.add(
      new Option(
        "种子 " + seeds[Math.floor(i / batch)] + " · " + String(i % batch).padStart(2, "0"),
        i,
      ),
    );
    return c.score - prior.curves[i].score;
  });
  tick.max = limit - 1;
  by("solo").hidden = groups.length !== 3;
  if (Math.min(...deltas) < 0) by("worst").textContent = "回报下降最多";
  if (Math.max(...deltas) < 0) by("best").textContent = "回报下降最少";
  const ctx = plot.getContext("2d");
  function draw() {
    const metric = by("metric").value,
      pole = metric === "pole";
    const t = Number(tick.value);
    const curves = groups.map((g) => g.curves[Number(pick.value)]);
    const data = curves.map((c, i) => (i === 0 && by("only").checked ? [] : c[metric]));
    const width = plot.clientWidth,
      height = plot.clientHeight,
      dpr = window.devicePixelRatio || 1;
    plot.width = Math.round(width * dpr);
    plot.height = Math.round(height * dpr);
    ctx.scale(dpr, dpr);
    const left = 46,
      right = width - 14,
      top = 14,
      bottom = height - 27;
    const m = pole ? Math.max(20, Math.ceil(Math.max(...data.flat().map(Math.abs)) / 20) * 20) : 3;
    const x = (i) => left + ((right - left) * i) / limit,
      y = (v) => top + ((bottom - top) * (m - v)) / (2 * m);
    const stroke = (x1, y1, x2, y2, c) => {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = c;
      ctx.lineWidth = 1;
      ctx.stroke();
    };
    ctx.font = "12px system-ui";
    ctx.fillStyle = "#546c66";
    ctx.textAlign = "center";
    for (let i = 0; i <= limit; i += hz) {
      stroke(x(i), top, x(i), bottom, "#e5ece9");
      ctx.fillText(i / hz + "s", x(i), height - 7);
    }
    ctx.textAlign = "right";
    for (let i = -2; i <= 2; i++) {
      const value = (i * m) / 2;
      stroke(left, y(value), right, y(value), value ? "#e5ece9" : "#a1bab1");
      ctx.fillText(value, left - 7, y(value) + 4);
    }
    stroke(x(t), top, x(t), bottom, "#699789");
    data.forEach((values, index) => {
      ctx.beginPath();
      ctx.strokeStyle = colors[index];
      ctx.lineWidth = 2;
      values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
      ctx.stroke();
      if (t < values.length) {
        ctx.fillStyle = colors[index];
        ctx.beginPath();
        ctx.arc(x(t), y(values[t]), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "white";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    });
    by("time").textContent = score(t / hz, 3) + " s";
    by("values").innerHTML = curves
      .map((c, i) => {
        const value =
          t < c.cart.length ? score(c.cart[t], 3) + " m　" + score(c.pole[t], 1) + "°" : "已结束";
        const note = c.completed ? "跑满 5 秒" : score(c.cart.length / hz, 2) + " s 越界";
        return line(
          '<div style="color:' +
            colors[i] +
            '">' +
            label(groups[i]) +
            "<small>" +
            note +
            "</small></div>",
          value + "<small>回合回报 " + score(c.score) + "</small>",
        );
      })
      .join("");
  }
  function jump(n) {
    tick.value = n;
    draw();
  }
  by("best").onclick = () => {
    pick.value = deltas.indexOf(Math.max(...deltas));
    draw();
  };
  by("worst").onclick = () => {
    pick.value = deltas.indexOf(Math.min(...deltas));
    draw();
  };
  by("begin").onclick = () => jump(0);
  by("one").onclick = () => jump(hz);
  by("end").onclick = () => jump(limit - 1);
  plot.onclick = (e) =>
    jump(
      Math.round(
        ((e.clientX - plot.getBoundingClientRect().left - 46) / (plot.clientWidth - 60)) * limit,
      ),
    );
  by("only").onchange = by("metric").onchange = pick.onchange = tick.oninput = draw;
  new ResizeObserver(draw).observe(plot);
  draw();
})();
