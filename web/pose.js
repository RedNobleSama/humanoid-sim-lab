"use strict";

// MuJoCo 提供每个刚体的 xyz 与 wxyz。这里仅投影和着色，从不积分或预测缺失状态。
function jointLabel(name) {
  const parts = name.replace(/_joint$/, "").split("_");
  const words = {
    aahead: "头部",
    left: "左",
    right: "右",
    hip: "髋",
    knee: "膝",
    ankle: "踝",
    waist: "腰",
    shoulder: "肩",
    elbow: "肘",
    wrist: "腕",
    pitch: "俯仰",
    roll: "横滚",
    yaw: "偏航",
  };
  return parts.map((p) => words[p] || p).join("");
}

const HumanoidPose = (() => {
  const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  function meshRenderer(canvas, model) {
    const gl = canvas.getContext("webgl", {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
    });
    if (!gl) return null;
    const program = gl.createProgram();
    function shader(type, code) {
      const s = gl.createShader(type);
      gl.shaderSource(s, code);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw Error(gl.getShaderInfoLog(s));
      gl.attachShader(program, s);
      gl.deleteShader(s);
    }
    shader(
      gl.VERTEX_SHADER,
      `
      precision highp float;
      attribute vec3 position, normal;
      uniform vec3 origin, right, up, eye, shift;
      uniform vec4 rotation;
      uniform vec2 scale;
      uniform float dark, focus;
      varying vec3 color;
      vec3 rotatePoint(vec3 p){
        vec3 q=rotation.yzw;
        return p+2.0*cross(q,cross(q,p)+rotation.x*p);
      }
      void main(){
        vec3 world=rotatePoint(position)+shift;
        vec3 d=world-origin;
        gl_Position=vec4(dot(d,right)*scale.x, dot(d,up)*scale.y, -dot(d,eye)*0.3, 1.);
        vec3 n=normalize(rotatePoint(normal));
        vec3 light=normalize(eye*0.45-right*0.65+vec3(0.,0.,1.0));
        float key=max(0.,dot(n,light));
        float fill=0.5+0.5*dot(n,normalize(right+eye));
        float spec=pow(max(0.,dot(n,normalize(eye+light))),28.);
        float rim=pow(1.-abs(dot(n,eye)),3.);
        vec3 albedo=mix(vec3(0.84,0.89,0.91),vec3(0.12,0.15,0.17),dark);
        albedo=mix(albedo,vec3(0.24,0.88,0.72),focus*0.53);
        color=albedo*(0.35+0.58*key+0.18*fill)+0.20*spec+vec3(0.13,0.19,0.20)*rim;
      }`,
    );
    shader(
      gl.FRAGMENT_SHADER,
      `
      precision mediump float;
      varying vec3 color;
      void main(){gl_FragColor=vec4(color,1.);}
    `,
    );
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const u = {};
    for (const name of [
      "origin",
      "right",
      "up",
      "eye",
      "scale",
      "shift",
      "rotation",
      "dark",
      "focus",
    ]) {
      u[name] = gl.getUniformLocation(program, name);
    }
    const vert = gl.getAttribLocation(program, "position"),
      norm = gl.getAttribLocation(program, "normal");
    gl.enableVertexAttribArray(vert);
    gl.enableVertexAttribArray(norm);
    function buffer(type, encoded) {
      const array = bytes(encoded),
        b = gl.createBuffer();
      gl.bindBuffer(type, b);
      gl.bufferData(type, array, gl.STATIC_DRAW);
      return { b, count: array.byteLength / 2 };
    }
    const parts = model.parts.map((part) => ({
      id: part.body,
      dark: part.shade ?? (part.dark ? 1 : 0),
      v: buffer(gl.ARRAY_BUFFER, part.vertices),
      f: buffer(gl.ELEMENT_ARRAY_BUFFER, part.triangles),
    }));
    gl.enable(gl.DEPTH_TEST);
    return (bodies, cam, focus) => {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      for (const field of ["origin", "right", "up", "eye"])
        gl.uniform3fv(u[field], cam[field]);
      gl.uniform2f(u.scale, (cam.px * 2) / cam.w, (cam.px * 2) / cam.h);
      for (const { id, dark, v, f } of parts) {
        const body = bodies[id];
        gl.uniform3fv(u.shift, body.subarray(0, 3));
        gl.uniform4fv(u.rotation, body.subarray(3));
        gl.uniform1f(u.dark, dark);
        gl.uniform1f(u.focus, focus === id ? 1 : 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, v.b);
        gl.vertexAttribPointer(vert, 3, gl.SHORT, true, 12, 0);
        gl.vertexAttribPointer(norm, 3, gl.SHORT, true, 12, 6);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, f.b);
        gl.drawElements(gl.TRIANGLES, f.count, gl.UNSIGNED_SHORT, 0);
      }
    };
  }

  function size(canvas, w, h) {
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    if (
      canvas.width !== Math.round(w * ratio) ||
      canvas.height !== Math.round(h * ratio)
    ) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    return ratio;
  }
  function context(canvas, w, h) {
    const dpr = size(canvas, w, h),
      c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    return c;
  }
  function line(c, a, b, color, width = 1) {
    c.beginPath();
    c.moveTo(a[0], a[1]);
    c.lineTo(b[0], b[1]);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  }
  function camera(bodies, w, h, yaw, pitch, zoom, layout) {
    const a = (yaw * Math.PI) / 180,
      e = (pitch * Math.PI) / 180;
    const right = [-Math.sin(a), Math.cos(a), 0],
      up = [
        -Math.cos(a) * Math.sin(e),
        -Math.sin(a) * Math.sin(e),
        Math.cos(e),
      ];
    const eye = [
      Math.cos(a) * Math.cos(e),
      Math.sin(a) * Math.cos(e),
      Math.sin(e),
    ];
    const [x, y, z] = bodies[0];
    const origin = [
      x,
      y,
      layout.fixedBase ? z - 0.03 : clamp(0.72 * z + 0.09, 0.18, 0.69),
    ];
    const fallen = z < layout.fallHeight;
    const px = Math.min(h / 1.62, w / (fallen ? 1.95 : 1.25)) * zoom;
    function project(p) {
      const d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
      return [w / 2 + px * dot(d, right), h / 2 - px * dot(d, up), dot(d, eye)];
    }
    return { right, up, eye, origin, px, w, h, project };
  }
  function ground(c, b, cam, frame) {
    const { w, h, origin, project, px, eye } = cam;
    const x = Math.round(origin[0] * 4) / 4,
      y = Math.round(origin[1] * 4) / 4;
    const half = Math.min(30, Math.ceil(((w + h) / px) * 6));
    const ink = c.createLinearGradient(0, 0, 0, h);
    ink.addColorStop(0, "#a0e3df00");
    ink.addColorStop(0.32, "#a0e3df00");
    ink.addColorStop(0.78, "#a0e3df35");
    ink.addColorStop(1, "#a0e3df06");
    for (let i = -half; i <= half; i++) {
      const dx = x + i / 4,
        dy = y + i / 4;
      line(
        c,
        project([dx, y - 8, 0]),
        project([dx, y + 8, 0]),
        ink,
        Number.isInteger(dx) ? 1.4 : 0.8,
      );
      line(
        c,
        project([x - 8, dy, 0]),
        project([x + 8, dy, 0]),
        ink,
        Number.isInteger(dy) ? 1.4 : 0.8,
      );
    }
    for (const [id, r] of [
      [0, 0.54],
      [frame.ids[0], 0.21],
      [frame.ids[1], 0.21],
    ]) {
      const [cx, cy] = project([b[id][0], b[id][1], 0]);
      c.save();
      c.translate(cx, cy);
      c.scale(1, Math.max(0.16, eye[2]));
      const radius = r * px;
      const shade = c.createRadialGradient(0, 0, 0, 0, 0, radius);
      shade.addColorStop(0, id === 0 ? "#0817208a" : "#081720ab");
      shade.addColorStop(1, "#0e202400");
      c.fillStyle = shade;
      c.fillRect(-radius, -radius, radius * 2, radius * 2);
      if (
        id !== 0 &&
        frame.feet &&
        frame.feet[id === frame.ids[0] ? 0 : 1] > frame.limit
      ) {
        c.strokeStyle = id === frame.ids[0] ? "#77e7c5" : "#82c6ff";
        c.lineWidth = 1.8;
        c.beginPath();
        c.arc(0, 0, 0.155 * px, 0, 2 * Math.PI);
        c.stroke();
      }
      c.restore();
    }
  }
  // 无 WebGL 的浏览器仍然使用同一组刚体变换，显示可旋转的运动学骨架。
  function skeleton(c, b, cam, layout) {
    const { project, px } = cam;
    const local = (id, [dx, dy, dz]) => {
      const [x, y, z, w, i, j, k] = b[id];
      const a = 2 * (j * dz - k * dy),
        m = 2 * (k * dx - i * dz),
        n = 2 * (i * dy - j * dx);
      return [
        x + dx + w * a + j * n - k * m,
        y + dy + w * m + k * a - i * n,
        z + dz + w * n + i * m - j * a,
      ];
    };
    const lines = [];
    function limb(a, z, r, dark = false) {
      const p = project(a),
        q = project(z);
      lines.push({ p, q, r, dark, depth: (p[2] + q[2]) / 2 });
    }
    // 关节之外可能还有固定连接。按各自的刚体树绘制，不借用其他机型的编号。
    layout.parents.forEach((parent, id) => {
      if (parent < 0) return;
      const root = parent === 0;
      limb(b[parent], b[id], root ? 0.1 : 0.066, root);
    });
    for (const foot of layout.feet) {
      limb(
        local(foot, [-0.05, 0, -0.012]),
        local(foot, [0.115, 0, -0.012]),
        0.056,
        true,
      );
    }
    c.lineCap = "round";
    for (const { p, q, r, dark } of lines.sort((a, b) => a.depth - b.depth)) {
      line(c, p, q, "#0b2028", r * px + 2);
      line(c, p, q, dark ? "#32434c" : "#aabfc7", r * px);
      line(
        c,
        [p[0] - 2, p[1] - 2],
        [q[0] - 2, q[1] - 2],
        dark ? "#45565f" : "#eef4fa",
        r * px * 0.68,
      );
    }
    c.lineCap = "butt";
  }
  function marker(c, cam, b, name) {
    const [x, y] = cam.project(b);
    const text = name;
    c.font = "600 13px system-ui";
    const length = c.measureText(text).width + 20;
    const right =
        x < length + 70 || (x >= cam.w / 2 && x < cam.w - length - 70),
      sign = right ? 1 : -1;
    const tx = clamp(right ? x + 55 : x - 55 - length, 9, cam.w - length - 9);
    const ty = clamp(y - 35, 58, cam.h - 59);
    const end = right ? tx : tx + length;
    line(c, [x, y], [x + sign * 22, ty], "#92fada", 1.4);
    line(c, [x + sign * 22, ty], [end, ty], "#92fada", 1.4);
    c.fillStyle = "#0b352f";
    c.beginPath();
    c.arc(x, y, 6, 0, Math.PI * 2);
    c.fill();
    c.strokeStyle = "#aaf6df";
    c.lineWidth = 2;
    c.stroke();
    c.beginPath();
    c.arc(x, y, 2, 0, Math.PI * 2);
    c.fillStyle = "#c4ffee";
    c.fill();
    c.beginPath();
    c.roundRect(tx, ty - 13, length, 26, 6);
    c.fillStyle = "#103a36";
    c.fill();
    c.strokeStyle = "#70dcb890";
    c.lineWidth = 1;
    c.stroke();
    c.fillStyle = "#bbffeb";
    c.fillText(text, tx + 10, ty + 4.5);
  }
  function path(c, w, h, data, index) {
    const X = data.frames.map((f) => f.position[0]),
      Y = data.frames.map((f) => f.position[1]);
    const [xmin, xmax, ymin, ymax] = [
      X.reduce((x, y) => Math.min(x, y)),
      X.reduce((x, y) => Math.max(x, y)),
      Y.reduce((x, y) => Math.min(x, y)),
      Y.reduce((x, y) => Math.max(x, y)),
    ];
    const scale = Math.min(
      (w - 84) / Math.max(0.05, xmax - xmin),
      (h - 115) / Math.max(0.05, ymax - ymin),
    );
    const point = (i) => [
      w / 2 + (X[i] - (xmin + xmax) / 2) * scale,
      h / 2 - (Y[i] - (ymin + ymax) / 2) * scale,
    ];
    for (let x = 0; x < w; x += 32) line(c, [x, 0], [x, h], "#e0fff913");
    for (let y = 0; y < h; y += 32) line(c, [0, y], [w, y], "#e0fff913");
    for (let i = 1; i < X.length; i++)
      line(c, point(i - 1), point(i), i <= index ? "#8affd9" : "#a0b9b9", 3);
    const [cx, cy] = point(index);
    c.beginPath();
    c.arc(cx, cy, 6, 0, Math.PI * 2);
    c.fillStyle = "#c2ffeb";
    c.fill();
    c.textAlign = "center";
    c.font = "13px system-ui";
    c.fillText(data.frames[index].t.toFixed(2) + " s", cx, cy - 15);
    c.textAlign = "right";
    c.fillText("X →   Y ↑", w - 18, h - 19);
  }
  return function createPose(prefix = "") {
    const $ = (id) => document.getElementById(prefix + id);
    const viewport = $("viewport"),
      floor = $("floor"),
      mesh = $("mesh"),
      top = $("overlay");
    let data,
      poses,
      drawMesh,
      idx,
      joint,
      name,
      drag,
      zoom = 1,
      yaw = -54,
      pitch = 15;
    const angles = {
      angle: [-54, 15],
      side: [-90, 9],
      left: [78, 8],
      front: [0, 9],
      above: [-90, 78],
    };
    function draw() {
      if (!data) return;
      const w = viewport.clientWidth,
        h = viewport.clientHeight;
      if (!w || !h) return;
      const lower = context(floor, w, h),
        c = context(top, w, h);
      if (!poses) {
        path(c, w, h, data, idx);
        return;
      }
      size(mesh, w, h);
      const layout = data.layout;
      const count = layout.parents.length;
      const bodies = Array.from({ length: count }, (_, n) => {
        const offset = (idx * count + n) * 7;
        return poses.subarray(offset, offset + 7);
      });
      const focus = layout.jointBodies[joint];
      const cam = camera(bodies, w, h, yaw, pitch, zoom, layout);
      ground(lower, bodies, cam, {
        feet: data.frames[idx].feet,
        limit: data.limit,
        ids: layout.feet,
      });
      if (drawMesh) drawMesh(bodies, cam, focus);
      else skeleton(c, bodies, cam, layout);
      if (name) marker(c, cam, bodies[focus], name);
    }
    function preset(key) {
      [yaw, pitch] = angles[key];
      zoom = 1;
      $("view").value = key;
      draw();
    }
    $("view").onchange = () => preset($("view").value);
    $("reset").onclick = () => preset("angle");
    top.onpointerdown = (e) => {
      if (poses) {
        drag = [e.clientX, e.clientY, yaw, pitch];
        top.setPointerCapture(e.pointerId);
      }
    };
    top.onlostpointercapture = () => (drag = null);
    top.onpointermove = (e) => {
      if (drag) {
        yaw = drag[2] - (e.clientX - drag[0]) * 0.6;
        pitch = clamp(drag[3] + (e.clientY - drag[1]) * 0.45, 3, 89);
        $("view").value = "custom";
        draw();
      }
    };
    top.addEventListener(
      "wheel",
      (e) => {
        if (!poses || e.ctrlKey) return;
        e.preventDefault();
        zoom = clamp(zoom * Math.exp(-e.deltaY * 0.001), 0.65, 2.1);
        draw();
      },
      { passive: false },
    );
    mesh.addEventListener("webglcontextlost", () => {
      drawMesh = null;
      mesh.hidden = true;
      $("viewLabel").textContent = "运动学骨架";
      draw();
    });
    new ResizeObserver(draw).observe(viewport);
    return {
      preset,
      load(record, model) {
        data = record;
        poses = record.poses ? new Float32Array(bytes(record.poses)) : null;
        if (
          poses &&
          (model.robot !== record.robot ||
            poses.length !==
              record.frames.length * record.layout.parents.length * 7)
        ) {
          throw Error("模型与轨迹的刚体数量不符");
        }
        if (poses && !drawMesh) {
          try {
            drawMesh = meshRenderer(mesh, model);
          } catch {
            drawMesh = null;
          }
        }
        mesh.hidden = !poses || !drawMesh;
        $("view").hidden = $("reset").hidden = !poses;
        $("viewLabel").textContent = poses
          ? drawMesh
            ? record.robot.toUpperCase() + "   /   3D 姿态"
            : record.robot.toUpperCase() + "   /   运动学骨架"
          : "世界坐标   /   XY 轨迹";
        $("hint").textContent = poses
          ? "拖动旋转 · 滚轮缩放"
          : "旧版记录 · 缺少朝向";
        top.setAttribute(
          "aria-label",
          poses ? "拖动旋转姿态，滚轮缩放" : "基座在世界 XY 平面的轨迹",
        );
      },
      show(index, focus, label) {
        idx = index;
        joint = focus;
        name = label;
        draw();
      },
    };
  };
})();
