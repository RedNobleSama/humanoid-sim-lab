#!/usr/bin/env bash
# 由 ./sim 调用。不同克隆使用不同的临时用户服务，不创建开机启动项。
set -euo pipefail
unit="g1-lab-$(printf '%s' "$PWD" | sha256sum | cut -c1-12).service"
url=http://127.0.0.1:8929/
if ! command -v systemd-run >/dev/null || ! systemctl --user show-environment &>/dev/null; then
    echo '没有用户级 systemd，请执行 ./sim start，在终端用 Ctrl+C 退出。' >&2
    exit 1
fi
if [[ "$1" == running ]]; then
    exec systemctl --user is-active --quiet "$unit"
fi
if [[ "$1" == stop ]]; then
    if systemctl --user is-active --quiet "$unit"; then
        systemctl --user stop "$unit"
        echo '已停止后台实验台。'
    else
        echo '没有后台实验台。前台运行的 ./sim start 可在对应终端按 Ctrl+C 停止。'
    fi
    exit 0
fi
if ! systemctl --user is-active --quiet "$unit"; then
    systemd-run --user --quiet --collect --unit="$unit" --working-directory="$PWD" \
        "$PWD/sim" start --no-open
fi
if .venv/bin/python - <<'PY'
from time import sleep
from urllib.request import build_opener, ProxyHandler
client = build_opener(ProxyHandler({}))
for _ in range(60):
    try:
        with client.open("http://127.0.0.1:8929/", timeout=0.5) as res:
            if "G1 运动实验室" in res.read(2048).decode("utf8", errors="ignore"):
                break
    except OSError:
        pass
    sleep(0.1)
else:
    raise SystemExit(1)
PY
then
    if systemctl --user is-active --quiet "$unit"; then
        echo "实验台已就绪  $url  执行 ./sim stop 可停止。"
        exit 0
    fi
fi
echo "启动未成功，运行 journalctl --user -u $unit 查看日志，或用 ./sim start --port 8931。" >&2
exit 1
