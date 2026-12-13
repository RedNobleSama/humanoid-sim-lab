"""本机 G1 控制台。可选 MuJoCo、独立 PhysX 或 Newton，网页复用同一套 29 轴显示模型。"""

import argparse
import asyncio
import io
import os
import time
import webbrowser
from collections import deque
from contextlib import nullcontext, suppress
from pathlib import Path

from aiohttp import WSMsgType, web
from PIL import Image

from isaac import regression

from . import backends, geometry, guide, replay, stresspage, study, trained
from .render import Camera, PoseDisplay
from .robot import STOP
from .ros import TIMEOUT, Bridge

PUBLIC = Path(__file__).resolve().parents[1] / "web"
VIEWS = {
    "angle": (125, -12, 2.15),
    "side": (90, -10, 2.15),
    "front": (180, -10, 2.15),
    "above": (90, -62, 2.28),
}


class Session:
    """一个服务器对应一台仿真机器人。多标签页共享状态。"""

    def __init__(self, robot, bridge=None):
        self.robot = robot
        self.bridge = bridge
        self.view = "angle"
        self.rate = 1.0
        self.revision = 0
        self.trace = deque(maxlen=301)
        self.knees = [robot.names.index(side + "_knee_joint") for side in ("left", "right")]
        self.reset()

    def capture(self):
        self.reading = self.robot.state()
        self.trace.append([self.reading["time"], *(self.reading["q"][knee] for knee in self.knees)])

    def reset(self):
        self.robot.reset()
        self.trace.clear()
        self.capture()
        self.start_height = self.reading["position"][2]
        self.rate = 1.0
        self.cmd = STOP
        self.paused = False
        self.active = True
        self.lesson = ""
        self.source = "local"
        self.revision += 1

    def command(self, msg):
        op = msg["op"]
        if op == "view" and msg["value"] in VIEWS:
            self.view = msg["value"]
        elif op == "rate" and msg["value"] in (0.25, 0.5, 1.0):
            self.rate = float(msg["value"])
        elif op == "reset":
            self.reset()
        elif op == "pause":
            self.paused = not self.paused
            if not self.paused and self.lesson in {"done", "dropped"}:
                self.lesson = ""
        elif op == "step":
            if self.lesson in {"done", "dropped"}:
                self.lesson = ""
            self.paused = True
            self.advance()
        elif op == "move" and self.source != "ros":
            new_cmd = self.robot.policy.command(msg["value"])
            if not self.active or self.robot.fallen:
                self.reset()
            self.lesson = ""
            self.cmd = tuple(new_cmd.tolist())
            self.paused = False
        elif op == "trial" and self.source != "ros":
            self.reset()
            self.lesson = "walk"
            self.cmd = (0.5, 0.0, 0.0)
        elif op == "drop" and self.source != "ros":
            self.reset()
            self.active = False
            self.rate = 0.25
            self.lesson = "drop"
        else:
            raise ValueError("无效指令或 ROS 2 正在控制")
        self.revision += 1

    def advance(self):
        bridge = self.bridge
        if bridge:
            msg = bridge.read()
            if time.monotonic() - bridge.received < TIMEOUT:
                if not self.active or self.robot.fallen:
                    self.reset()
                self.cmd = tuple(self.robot.policy.command(msg).tolist())
                self.source, self.lesson = "ros", ""
            elif self.source == "ros":
                self.cmd = STOP
                self.source = "local"
        self.robot.step(self.cmd, active=self.active)
        self.capture()
        if self.lesson == "walk" and self.robot.ticks >= 300:
            self.paused = True
            self.lesson = "done"
        if self.lesson == "drop" and self.robot.ticks >= 50:
            self.paused = True
            self.lesson = "dropped"
        if bridge:
            bridge.publish(self.reading)

    def values(self):
        r = self.robot
        return {
            "t": self.reading["time"],
            "backend": r.backend,
            "startHeight": self.start_height,
            "policy": "student" if r.policy.model_file else "expert",
            "cmd": self.cmd,
            "vx": self.reading["linear"][0],
            "x": self.reading["position"][0],
            "y": self.reading["position"][1],
            "z": self.reading["position"][2],
            "knees": self.trace[-1][1:],
            "view": self.view,
            "rate": self.rate,
            "paused": self.paused,
            "active": self.active,
            "source": self.source,
            "ros": bool(self.bridge),
            "fallen": self.reading["fallen"],
            "lesson": self.lesson,
            "revision": self.revision,
        }


class Console:
    def __init__(self, session):
        self.sim = session
        self.clients = set()
        self.dirty = True

    async def socket(self, request):
        if request.headers.get("Origin") != f"http://{request.host}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=2048, heartbeat=15, compress=False)
        await ws.prepare(request)
        await ws.send_json({"history": list(self.sim.trace)})
        self.clients.add(ws)
        self.dirty = True
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    self.sim.command(msg.json())
                    self.dirty = True
                except (ValueError, TypeError, KeyError, OverflowError):
                    await ws.send_json({"error": "控制未生效，请核对指令或等待 ROS 2 释放控制。"})
        finally:
            self.clients.discard(ws)
        return ws

    async def loop(self):
        session = self.sim
        camera = self.camera
        deadline = time.monotonic()
        last_frame = 0.0

        try:
            while True:
                if not self.clients and not session.bridge:
                    await asyncio.sleep(0.15)
                    deadline = time.monotonic()
                    continue
                now = time.monotonic()
                if session.paused:
                    if session.bridge:
                        session.bridge.read()
                    deadline = now
                else:
                    # 最多补 3 次，避免慢设备在后台积压数秒的物理计算。
                    interval = session.robot.dt / session.rate
                    deadline = max(deadline, now - 2 * interval)
                    while deadline <= now and not session.paused:
                        session.advance()
                        if session.paused:
                            self.dirty = True
                        deadline += interval
                if self.clients and (
                    self.dirty or (not session.paused and now - last_frame >= 0.038)
                ):
                    az, el, dist = VIEWS[session.view]
                    if session.robot.fallen:
                        el = min(el, -30)
                    if self.display is not None:
                        self.display.update(session.reading)
                    rgb = camera.image(azimuth=az, elevation=el, distance=dist)
                    data = io.BytesIO()
                    Image.fromarray(rgb).save(data, format="JPEG", quality=86)
                    frame = data.getvalue()
                    last_frame = now
                    state = session.values()
                    self.dirty = False
                    for client in tuple(self.clients):
                        try:
                            async with asyncio.timeout(0.25):
                                await client.send_json(state)
                                await client.send_bytes(frame)
                        except (TimeoutError, OSError):
                            self.clients.discard(client)
                await asyncio.sleep(
                    0.016 if session.paused else max(0.001, deadline - time.monotonic())
                )
        finally:
            camera.close()

    async def cleanup(self, app):
        # 宽图在窄窗口中只裁切地面两侧，保留完整头部与双脚。
        robot = self.sim.robot
        self.display = None if robot.backend == "mujoco" else PoseDisplay(robot.display_model)
        self.camera = Camera(self.display or robot, width=1248, height=560)
        task = asyncio.create_task(self.loop())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def shutdown(self, app):
        for ws in tuple(self.clients):
            await ws.close(code=1001, message=b"Simulation ended")


async def static(request):
    name = request.path[1:] or "index.html"
    if name == "favicon.ico":
        return web.Response(status=204)
    if name == "stress":
        try:
            html = await asyncio.to_thread(stresspage.latest_page)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return web.Response(
                status=422, text="扰动记录无法校验，请检查 runs/stress 中的实验目录。"
            )
        return web.Response(text=html, content_type="text/html")
    if name == "training":
        try:
            html = await asyncio.to_thread(trained.latest_page)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return web.Response(
                status=422, text="最近的训练记录无法核对。请检查 runs/gaits 中的实验文件。"
            )
        return web.Response(text=html, content_type="text/html")
    if name == "regress":
        try:
            html = await asyncio.to_thread(regression.latest_page)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            return web.Response(
                status=422,
                text="最近的回归记录无法核对，请用 ./sim regress --verify 结果目录 检查。",
            )
        return web.Response(text=html, content_type="text/html")
    if name == "replay":
        return web.Response(text=replay.page(), content_type="text/html")
    if name in guide.PAGES:
        return web.Response(text=guide.page(name), content_type="text/html")
    if name not in {
        "index.html",
        "style.css",
        "app.js",
        "study.css",
        "study.js",
        "guide.css",
        "guide.js",
        "stress.js",
        "stress.css",
        "training.js",
        "training.css",
        "regression.js",
        "regression.css",
        "replay.js",
        "replay.css",
        "pose.js",
    }:
        raise web.HTTPNotFound()
    return web.FileResponse(PUBLIC / name)


def make_app(session, port):
    @web.middleware
    async def local(request, handler):
        if request.host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            raise web.HTTPForbidden()
        resp = await handler(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; "
            "connect-src 'self' ws://127.0.0.1:" + str(port) + " ws://localhost:" + str(port)
        )
        return resp

    # 首次请求在后台线程里采集，之后只读缓存。此实例与交互机器人完全分离。
    study_lock = asyncio.Lock()
    study_page = None

    async def analysis(request):
        nonlocal study_page
        async with study_lock:
            if study_page is None:
                study_page = await asyncio.to_thread(lambda: study.page(study.collect()))
        return web.Response(text=study_page, content_type="text/html")

    replay_lock = asyncio.Lock()

    async def playback(request):
        if request.headers.get("Origin") not in (None, f"http://{request.host}"):
            raise web.HTTPForbidden()
        key = request.match_info["key"]

        def output():
            if key == "catalog":
                return replay.encode(replay.catalog())
            if key == "model":
                return replay.encode(geometry.meshes())
            return replay.encode(replay.for_web(key))

        try:
            async with replay_lock:
                body = await asyncio.to_thread(output)
            return web.Response(text=body, content_type="application/json")
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
            msg = (
                str(exc)
                if isinstance(exc, ValueError)
                else "无法读取步态归档，请用 ./sim records 核对。"
            )
            return web.json_response({"error": msg}, status=400)

    app = web.Application(middlewares=[local])
    console = Console(session)
    app.router.add_get("/ws", console.socket)
    app.router.add_get("/study", analysis)
    app.router.add_get("/api/replay/{key}", playback)
    app.router.add_get("/{name:.*}", static)
    app.cleanup_ctx.append(console.cleanup)
    app.on_shutdown.append(console.shutdown)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int)
    parser.add_argument("--ros", action="store_true")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    parser.add_argument(
        "--headless", action="store_true", help="只运行 ROS 2，不创建网页和图形上下文"
    )
    backends.options(parser)
    args = parser.parse_args()
    if args.headless and not args.ros:
        parser.error("--headless 请配合 ./sim ros 使用")
    default_port = {"mujoco": 8929, "physx": 8934, "newton": 8935}[args.backend]
    port = args.port if args.port is not None else (8930 if args.ros else default_port)
    if not 1024 <= port <= 65535:
        parser.error("端口范围为 1024 至 65535")
    model = trained.select(parser, args)
    with (
        backends.simulation(args.backend, model) as robot,
        Bridge() if args.ros else nullcontext() as bridge,
    ):
        session = Session(robot, bridge)
        if bridge:
            print("ROS 2 Jazzy 已启动。另开终端执行 ./sim ros2 topic list", flush=True)
        if args.headless:
            tick = time.monotonic()
            try:
                while True:
                    session.advance()
                    tick = max(tick + robot.dt, time.monotonic())
                    time.sleep(max(0, tick - time.monotonic()))
            except KeyboardInterrupt:
                return
        url = f"http://127.0.0.1:{port}/"

        def ready(_):
            print(f"G1 实验室 · {robot.backend}   {url}   在本终端按 Ctrl+C 退出。", flush=True)
            if not args.no_open and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
                webbrowser.open(url)

        try:
            web.run_app(
                make_app(session, port), host="127.0.0.1", port=port, print=ready, access_log=None
            )
        except OSError as exc:
            raise SystemExit(
                f"启动失败 {exc}。如果端口已占用，打开 {url} 或使用 --port 指定其他端口。"
            ) from exc


if __name__ == "__main__":
    main()
