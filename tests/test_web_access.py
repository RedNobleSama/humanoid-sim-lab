"""监听设置只属于当前工程，时序和地址检查不需要开启真实端口。"""

import asyncio
import sys
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from lab import guide, listen
from lab.web import LOCAL_IP, browser_access

IP = "192.0.2.10"
PORT = 8936


def test_listen_setting_is_local_and_validated(tmp_path, monkeypatch):
    setting = tmp_path / ".local/web-host"
    monkeypatch.setattr(listen, "SETTING", setting)
    assert listen.configured_host() == listen.LOOPBACK
    assert not setting.exists()
    listen.set_host(listen.ALL)
    assert listen.configured_host() == listen.ALL
    with pytest.raises(ValueError):
        listen.set_host("*")
    assert listen.configured_host() == listen.ALL
    setting.write_text("0.0.0.0\n127.0.0.1\n")
    with pytest.raises(ValueError):
        listen.configured_host()
    listen.set_host(listen.LOOPBACK)
    assert listen.configured_host() == listen.LOOPBACK


def test_change_restarts_active_project_units_only(tmp_path, monkeypatch, capsys):
    calls = []

    def service(action, key):
        assert listen.configured_host() == listen.ALL
        calls.append((action, key))
        return int(action == "running" and key != "t1")

    monkeypatch.setattr(listen, "SETTING", tmp_path / "web-host")
    monkeypatch.setattr(listen, "service", service)
    monkeypatch.setattr(sys, "argv", ["web-host"])
    listen.main()
    assert capsys.readouterr().out.strip() == listen.LOOPBACK and not calls
    monkeypatch.setattr(sys, "argv", ["web-host", listen.ALL])
    listen.main()
    assert [call for call in calls if call[0] != "running"] == [("stop", "t1"), ("serve", "t1")]
    assert "未设置登录验证" in capsys.readouterr().out


def request_status(destination, host, *, bind=listen.ALL, path="/", extra=()):
    async def serve(request):
        assert request[LOCAL_IP] == destination
        return web.Response(text="ok")

    async def check():
        transport = Mock()
        transport.get_extra_info.side_effect = lambda name, default=None: (
            (destination, PORT) if name == "sockname" else default
        )
        headers = [("Host", host), *extra]
        request = make_mocked_request("GET", path, headers=headers, transport=transport)
        return await browser_access(PORT, bind)(request, serve)

    return asyncio.run(check())


@pytest.mark.parametrize(
    ("bind", "destination", "name"),
    [
        (listen.LOOPBACK, listen.LOOPBACK, "localhost"),
        (listen.LOOPBACK, listen.LOOPBACK, listen.LOOPBACK),
        (listen.ALL, listen.LOOPBACK, "localhost"),
        (listen.ALL, IP, IP),
    ],
)
def test_page_and_same_origin_socket(bind, destination, name):
    host = f"{name}:{PORT}"
    assert request_status(destination, host, bind=bind).status == 200
    response = request_status(
        destination, host, bind=bind, path="/ws?robot=t1", extra=[("Origin", f"http://{host}")]
    )
    assert response.status == 200
    assert response.headers["Content-Security-Policy"].endswith(f"connect-src 'self' ws://{host}")
    assert "Access-Control-Allow-Origin" not in response.headers


@pytest.mark.parametrize(
    "host",
    ["localhost:8936", "127.0.0.1:8936", "example.org:8936", "192.0.2.11:8936", f"{IP}:8939"],
)
def test_host_must_match_actual_destination(host):
    with pytest.raises(web.HTTPForbidden):
        request_status(IP, host)


def test_duplicate_headers_and_cross_origin_access_are_rejected():
    host = f"{IP}:{PORT}"
    origin = ("Origin", f"http://{host}")
    with pytest.raises(web.HTTPForbidden):
        request_status(IP, host, bind=listen.LOOPBACK)
    with pytest.raises(web.HTTPForbidden):
        request_status(IP, host, extra=[("Host", host)])
    with pytest.raises(web.HTTPForbidden):
        request_status(
            IP, host, path="/api/replay/catalog", extra=[("Origin", "https://example.org")]
        )
    for extra in ([], [origin, origin], [("Origin", "null")], [("Origin", f"http://{IP}:8929")]):
        with pytest.raises(web.HTTPForbidden):
            request_status(IP, host, path="/ws?robot=g1", extra=extra)


def test_lan_guide_keeps_robot_and_fragment_and_leaves_local_tools_alone():
    html = guide.page("lessons", robot="t1", address=IP)
    assert f'href="http://{IP}:8936/replay?robot=t1#first"' in html
    assert f'href="http://{IP}:8939/joint?robot=n1"' in html
    assert 'href="http://127.0.0.1:89' not in html
    assert 'href="http://127.0.0.1:6006/"' in html
    assert 'href="/plan?robot=t1"' in html
    assert guide.page(offline=True, address=IP) == guide.page(offline=True)
