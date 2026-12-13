"""本地多机型控制台。每种机型的动力学、相机与控制状态相互独立。"""

import argparse
import asyncio
import io
import os
import time
import webbrowser
from collections import deque
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext, suppress
from pathlib import Path

from aiohttp import WSMsgType, web
from PIL import Image

from isaac import regression
from robots import ROBOTS, get_robot

from . import backends, geometry, guide, joint, listen, matchup, replay, stresspage, study, trained
from .render import Camera, PoseDisplay
from .robot import STOP, Robot
from .ros import TIMEOUT, Bridge

PUBLIC = Path(__file__).resolve().parents[1] / "web"
LOCAL_IP = web.RequestKey("local_ip", str)
VIEWS = {
    "angle": (125, -12, 2.15),
    "side": (90, -10, 2.15),
    "front": (180, -10, 2.15),
    "above": (90, -62, 2.28),
}


class Session:
    """同一服务器的同一机型共享状态。独立后端与 ROS 2 会话固定机型。"""

    def __init__(self, robot, bridge=None):
        self.robot = robot
        self.spec = getattr(robot, "spec", get_robot())
        self.bridge = bridge
        self.view = "angle"
        self.rate = 1.0
        self.revision = 0
        self.trace = deque(maxlen=301)
        self.knees = [robot.names.index(knee) for knee in self.spec.knees]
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
            "robot": self.spec.key,
            "label": self.spec.label,
            "axes": self.spec.axes,
            "actions": self.spec.actions,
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
    def __init__(self, session, choices, default):
        self.default = default
        self.sim = session
        self.choices = choices
        self.clients = set()
        self.dirty = True

    async def socket(self, request):
        ws = web.WebSocketResponse(max_msg_size=2048, heartbeat=15, timeout=2, compress=False)
        await ws.prepare(request)
        spec = self.sim.spec
        await ws.send_json(
            {
                "history": list(self.sim.trace),
                "profile": {
                    "key": spec.key,
                    "default": self.default,
                    "choices": self.choices,
                    "backends": spec.backends,
                    "student": spec.student,
                    "regression": spec.key in regression.PROTOCOLS,
                    "bounds": self.sim.robot.policy.bounds.tolist(),
                    "knees": spec.knees,
                    "reverse": spec.reverse,
                    "strafe": spec.strafe,
                },
            }
        )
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

    @asynccontextmanager
    async def running(self):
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

    async def shutdown(self):
        # 切换监听范围时并行关闭连接，避免等待每个离线设备的关闭回执。
        await asyncio.gather(
            *(ws.close(code=1001, message=b"Simulation ended", drain=False) for ws in self.clients)
        )


async def static(request, robot="g1"):
    name = request.path[1:] or "index.html"
    if name == "favicon.ico":
        return web.Response(status=204)
    if name == "stress":
        try:
            html = await asyncio.to_thread(stresspage.latest_page, robot)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return web.Response(
                status=422, text="扰动记录无法校验，请检查 runs/stress 中的实验目录。"
            )
        return web.Response(text=html, content_type="text/html")
    if name == "training":
        try:
            key = robot
            if key not in ROBOTS or not ROBOTS[key].student:
                raise web.HTTPBadRequest(text="此机型尚未接入学生策略。")
            html = await asyncio.to_thread(trained.latest_page, key)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return web.Response(
                status=422, text="最近的训练记录无法核对。请检查 runs/gaits 中的实验文件。"
            )
        return web.Response(text=html, content_type="text/html")
    if name == "regress":
        try:
            key = robot
            if key not in regression.PROTOCOLS:
                raise web.HTTPBadRequest(text="此机型尚未建立跨仿真回归协议。")
            html = await asyncio.to_thread(regression.latest_page, key)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            return web.Response(
                status=422,
                text="最近的回归记录无法核对，请用 ./sim regress --verify 结果目录 检查。",
            )
        return web.Response(text=html, content_type="text/html")
    if name in guide.PAGES:
        return web.Response(
            text=await asyncio.to_thread(guide.page, name, robot=robot, address=request[LOCAL_IP]),
            content_type="text/html",
        )
    if name not in {
        "index.html",
        "style.css",
        "app.js",
        "joint.css",
        "joint.js",
        "matchup.css",
        "matchup.js",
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


def browser_access(port, host):
    """按本次连接实际到达的网卡核对 Host。只接受同源的浏览器控制请求。"""

    @web.middleware
    async def check(request, handler):
        transport = request.transport
        local = transport.get_extra_info("sockname") if transport else None
        if not local or local[1] != port or host not in (listen.ALL, local[0]):
            raise web.HTTPForbidden()
        allowed = {f"{local[0]}:{port}"}
        if local[0] == listen.LOOPBACK:
            allowed.add(f"localhost:{port}")
            if host == listen.ALL:
                allowed.add(f"{listen.ALL}:{port}")
        if request.headers.getall("Host", []) != [request.host] or request.host not in allowed:
            raise web.HTTPForbidden()
        origins = request.headers.getall("Origin", [])
        if (origins or request.path == "/ws") and origins != [f"http://{request.host}"]:
            raise web.HTTPForbidden()
        request[LOCAL_IP] = local[0]
        resp = await handler(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; "
            f"connect-src 'self' ws://{request.host}"
        )
        return resp

    return check


def make_app(session, port, host=listen.LOOPBACK):
    default = session.spec.key
    can_switch = (
        session.robot.backend == "mujoco"
        and not session.bridge
        and not session.robot.policy.model_file
    )
    choices = {
        key: spec.label
        for key, spec in ROBOTS.items()
        if key == default or (can_switch and spec.ready())
    }

    def selected(request):
        key = request.query.get("robot", default)
        if key not in choices:
            raise web.HTTPBadRequest(text="此会话未开放该机型。请核对 ./sim robots 和启动参数。")
        return key

    async def index(request):
        selected(request)
        return web.FileResponse(PUBLIC / "index.html")

    async def profiles(request):
        return web.json_response(
            {
                "default": default,
                "listen": host,
                "robots": choices,
                "backend": session.robot.backend,
                "ros": bool(session.bridge),
            }
        )

    # 用到另一机型时才分配相机和仿真实例。没有客户端时对应物理循环暂停。
    consoles = {}
    start_lock = asyncio.Lock()
    running = AsyncExitStack()

    async def lifespan(app):
        async with running:
            initial = Console(session, choices, default)
            await running.enter_async_context(initial.running())
            consoles[default] = initial
            yield

    async def shutdown(app):
        for console in consoles.values():
            await console.shutdown()

    async def socket(request):
        key = selected(request)
        async with start_lock:
            if key not in consoles:
                try:
                    extra = Console(Session(Robot(robot=key)), choices, default)
                    await running.enter_async_context(extra.running())
                except (OSError, ValueError) as exc:
                    raise web.HTTPServiceUnavailable(text=str(exc)) from exc
                consoles[key] = extra
        return await consoles[key].socket(request)

    async def replay_page(request):
        return web.Response(text=replay.page(robot=selected(request)), content_type="text/html")

    # 首次请求在后台线程里采集，之后只读缓存。此实例与交互机器人完全分离。
    study_lock = asyncio.Lock()
    study_pages = {}

    async def analysis(request):
        key = selected(request)
        async with study_lock:
            if key not in study_pages:
                study_pages[key] = await asyncio.to_thread(lambda: study.page(study.collect(key)))
        return web.Response(text=study_pages[key], content_type="text/html")

    matched = {}

    async def matchup_page(request):
        current = selected(request)
        try:
            pair = matchup.choose_pair(
                choices, current, request.query.get("left"), request.query.get("right")
            )
            async with study_lock:
                if pair not in matched:
                    matched[pair] = await asyncio.to_thread(matchup.collect, pair=pair)
            html = await asyncio.to_thread(
                matchup.page, matched[pair], origin=current, choices=choices
            )
            return web.Response(text=html, content_type="text/html")
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

    async def joint_page(request):
        return web.Response(text=joint.page(selected(request)), content_type="text/html")

    async def joint_data(request):
        robot = selected(request)
        query = request.query
        try:
            delta = float(query["degrees"]) if "degrees" in query else None
            gain = float(query.get("gain", 1))
            name = query.get("joint", joint.DEFAULT_JOINT)
            async with study_lock:
                result = await asyncio.to_thread(joint.sample, robot, name, delta, gain)
            return web.Response(text=replay.encode(result), content_type="application/json")
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    replay_lock = asyncio.Lock()

    async def playback(request):
        key = request.match_info["key"]
        robot = selected(request)

        def output():
            if key == "catalog":
                return replay.encode(replay.catalog(robot))
            if key == "model":
                return replay.encode(geometry.meshes(robot))
            return replay.encode(replay.for_web(key, robot))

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

    async def resource(request):
        name = request.path[1:]
        if name in guide.PAGES or name in ("training", "regress", "stress"):
            key = selected(request)
            if name == "stress" and not ROBOTS[key].student:
                raise web.HTTPBadRequest(text="此机型尚未接入学生策略。")
            return await static(request, key)
        return await static(request)

    app = web.Application(middlewares=[browser_access(port, host)])
    app.router.add_get("/", index)
    app.router.add_get("/api/robots", profiles)
    app.router.add_get("/ws", socket)
    app.router.add_get("/replay", replay_page)
    app.router.add_get("/study", analysis)
    app.router.add_get("/matchup", matchup_page)
    app.router.add_get("/joint", joint_page)
    app.router.add_get("/api/joint", joint_data)
    app.router.add_get("/api/replay/{key}", playback)
    app.router.add_get("/{name:.*}", resource)
    app.cleanup_ctx.append(lifespan)
    app.on_shutdown.append(shutdown)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--host",
        choices=listen.HOSTS,
        help="仅覆盖本次实验台的监听地址，默认使用 ./sim web-host 设置",
    )
    parser.add_argument("--ros", action="store_true")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    parser.add_argument(
        "--headless", action="store_true", help="只运行 ROS 2，不创建网页和图形上下文"
    )
    backends.options(parser)
    args = parser.parse_args()
    if args.headless and not args.ros:
        parser.error("--headless 请配合 ./sim ros 使用")
    try:
        host = args.host or (listen.LOOPBACK if args.headless else listen.configured_host())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    model = trained.select(parser, args)
    default_port = get_robot(args.robot).web_port(args.backend)
    port = args.port if args.port is not None else (8930 if args.ros else default_port)
    if not 1024 <= port <= 65535:
        parser.error("端口范围为 1024 至 65535")
    with (
        backends.simulation(args.backend, model, robot=args.robot) as robot,
        Bridge(robot=args.robot) if args.ros else nullcontext() as bridge,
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
            if host == listen.ALL:
                print(
                    f"监听 {host}:{port}，未设登录验证。其他设备请使用本机网卡的 IPv4 地址。",
                    flush=True,
                )
            print(
                f"{robot.spec.label} 实验室 · {robot.backend}   {url}   在本终端按 Ctrl+C 退出。",
                flush=True,
            )
            if not args.no_open and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
                webbrowser.open(url)

        try:
            web.run_app(
                make_app(session, port, host), host=host, port=port, print=ready, access_log=None
            )
        except OSError as exc:
            raise SystemExit(
                f"启动失败 {exc}。如果端口已占用，打开 {url} 或使用 --port 指定其他端口。"
            ) from exc


if __name__ == "__main__":
    main()
