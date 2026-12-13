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
        packet = await ws.receive(timeout=4)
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


async def verify(port):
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
            await read_frame(ws, "cmd", [0.5, 0, 0])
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
    print("网页验证通过。已获取真实渲染帧，已测试单步、重连和来源限制。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8929)
    asyncio.run(asyncio.wait_for(verify(parser.parse_args().port), timeout=35))
