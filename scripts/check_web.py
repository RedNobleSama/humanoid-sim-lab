"""Test real frames, a single step, pause, reconnection, and local-only WebSocket access."""

import argparse
import asyncio
import io
import json

from aiohttp import ClientSession, WSMsgType, WSServerHandshakeError
from PIL import Image


async def read_frame(ws, key, value):
    state = None
    while True:
        packet = await ws.receive(timeout=16)
        if packet.type == WSMsgType.TEXT:
            state = json.loads(packet.data)
        elif packet.type == WSMsgType.BINARY:
            if state and state.get(key) == value:
                image = Image.open(io.BytesIO(packet.data))
                assert image.width >= 960 and image.height >= 500
                assert image.convert("L").getextrema()[1] > 150
                return state
        else:
            raise RuntimeError("没有收到仿真帧")


async def verify(port, backend, trial):
    url = f"http://127.0.0.1:{port}"
    async with ClientSession() as client:
        for path in [
            "/",
            "/app.js",
            "/style.css",
            "/plan",
            "/log",
            "/lessons",
            "/isaac-sim",
            "/study.js",
            "/study.css",
            "/stress",
            "/stress.js",
            "/stress.css",
            "/training",
            "/training.css",
            "/training.js",
            "/regress",
            "/regression.css",
            "/regression.js",
            "/replay",
            "/pose.js",
            "/replay.js",
            "/replay.css",
            "/guide.js",
            "/guide.css",
        ]:
            async with client.get(url + path) as response:
                assert response.status == 200
                assert await response.read()
        async with client.get(url + "/.git/config") as response:
            assert response.status == 404
        for route, code in [("catalog", 200), ("not-a-run.csv", 400), ("walk.csv", 400)]:
            async with client.get(url + "/api/replay/" + route) as response:
                assert response.status == code
                if code == 200:
                    assert isinstance(await response.json(), list)
        async with client.get(
            url + "/api/replay/catalog", headers={"Origin": "https://example.org"}
        ) as response:
            assert response.status == 403
        try:
            await client.ws_connect(url + "/ws", origin="https://example.org")
        except WSServerHandshakeError as error:
            assert error.status == 403
        else:
            raise AssertionError("跨来源访问应被拒绝")
        async with client.ws_connect(url + "/ws", origin=url) as ws:
            await ws.send_json({"op": "reset"})
            await ws.send_json({"op": "move", "value": [0.5, 0, 0]})
            moved = await read_frame(ws, "cmd", [0.5, 0, 0])
            assert moved["backend"] == backend and moved["active"]
            await ws.send_json({"op": "step"})
            state = await read_frame(ws, "paused", True)
            await ws.send_json({"op": "step"})
            new_state = await read_frame(ws, "t", round(state["t"] + 0.02, 4))
            assert new_state["paused"]
            # 核对独立分析不会修改已暂停的交互会话。
            async with client.get(url + "/study") as response:
                assert response.status == 200
                html = await response.text()
                assert "__DATA__" not in html and '"walks":' in html and '"stands":' in html
            async with client.get(url + "/api/replay/walk") as response:
                trace = await response.json()
                assert trace["version"] == 2 and len(trace["frames"]) == 300
                assert trace["frames"][trace["index"]]["t"] == 1
                assert len(trace["frames"][-1]["q"]) == 29 and trace["poses"]
        async with client.ws_connect(url + "/ws", origin=url) as ws:
            history = (await ws.receive_json(timeout=4))["history"]
            assert history[-1][0] == new_state["t"]
            await ws.send_json({"op": "reset"})
            await read_frame(ws, "paused", False)
            if trial:
                await ws.send_json({"op": "trial"})
                walk = await read_frame(ws, "lesson", "done")
                assert walk["t"] == 6 and walk["paused"] and not walk["fallen"]
                assert 2.4 < walk["x"] < 3.2 and abs(walk["y"]) < 0.4
                await ws.send_json({"op": "drop"})
                drop = await read_frame(ws, "lesson", "dropped")
                assert drop["t"] == 1 and drop["paused"] and not drop["active"]
                assert drop["fallen"] and drop["z"] < 0.25
                print(
                    f"{backend} · {walk['policy']} · 6 s 终点 ({walk['x']:.4f}, {walk['y']:+.4f}) m"
                    f" · 撤力 1 s 高度 {drop['z']:.4f} m"
                )
                await ws.send_json({"op": "reset"})
                upright = await read_frame(ws, "paused", False)
                assert upright["active"] and not upright["fallen"] and upright["z"] > 0.7
    print("网页验证通过。已获取真实渲染帧，已测试单步、重连和来源限制。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8929)
    parser.add_argument("--backend", choices=("mujoco", "physx", "newton"), default="mujoco")
    parser.add_argument(
        "--trial", action="store_true", help="额外验证行走、撤力和复位，使用单独的测试会话"
    )
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(verify(args.port, args.backend, args.trial), timeout=90))
