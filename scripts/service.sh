#!/usr/bin/env bash
# 各克隆、各默认机型使用独立的临时用户服务，不创建开机启动项。
set -euo pipefail
action="$1"; shift
case "$#" in
    0) robot=g1 ;;
    1) [[ "$1" == --robot=* ]] || exit 2; robot="${1#--robot=}" ;;
    2) [[ "$1" == --robot ]] || exit 2; robot="$2" ;;
    *) echo '用法 ./sim serve 或 ./sim stop，均可加 --robot 机型' >&2; exit 2 ;;
esac
port=$(python3 -m robots --port --robot "$robot")
unit="$robot-lab-$(printf '%s' "$PWD" | sha256sum | cut -c1-12).service"
url="http://127.0.0.1:$port/"
if ! command -v systemd-run >/dev/null || ! systemctl --user show-environment &>/dev/null; then
    echo "没有用户级 systemd，请执行 ./sim start --robot $robot，在终端用 Ctrl+C 退出。" >&2
    exit 1
fi
if [[ "$action" == running ]]; then
    exec systemctl --user is-active --quiet "$unit"
fi
if [[ "$action" == stop ]]; then
    if systemctl --user is-active --quiet "$unit"; then
        systemctl --user stop "$unit"
        echo "已停止 $robot 后台实验台。"
    else
        echo "没有以 $robot 启动的后台实验台。前台运行时可在对应终端按 Ctrl+C 停止。"
    fi
    exit 0
fi
if [[ ! -x .venv/bin/python ]]; then
    echo '请先执行 ./sim setup' >&2
    exit 1
fi
host=$(python3 -m lab.listen)
.venv/bin/python scripts/assets.py --offline --robot "$robot"
if ! systemctl --user is-active --quiet "$unit"; then
    systemd-run --user --quiet --collect --unit="$unit" --working-directory="$PWD" \
        "$PWD/sim" start --robot "$robot" --no-open
fi
if .venv/bin/python - "$url" "$robot" "$host" <<'PY'
import json
import sys
from time import sleep
from urllib.request import build_opener, ProxyHandler

client = build_opener(ProxyHandler({}))
for _ in range(80):
    try:
        with client.open(sys.argv[1] + "api/robots", timeout=0.5) as res:
            info = json.load(res)
            if (info["default"] == sys.argv[2] and info["backend"] == "mujoco"
                    and not info["ros"] and info.get("listen", "127.0.0.1") == sys.argv[3]):
                break
    except (OSError, ValueError, KeyError):
        pass
    sleep(0.1)
else:
    raise SystemExit(1)
PY
then
    if systemctl --user is-active --quiet "$unit"; then
        if [[ "$host" == 0.0.0.0 ]]; then
            echo "当前监听所有 IPv4 网卡，未设登录验证。"
        fi
        echo "实验台已就绪  $url  监听 $host:$port  执行 ./sim stop --robot $robot 可停止。"
        exit 0
    fi
fi
echo "启动未成功，运行 journalctl --user -u $unit 查看日志，或用 ./sim start --robot $robot --port 8931。" >&2
exit 1
