"""实验台的 IPv4 监听范围。每个工作目录独立设置，未配置时只允许本机访问。"""

import argparse
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from robots import ROBOTS

LOOPBACK = "127.0.0.1"
ALL = "0.0.0.0"
HOSTS = (LOOPBACK, ALL)
ROOT = Path(__file__).resolve().parents[1]
SETTING = ROOT / ".local" / "web-host"


def configured_host():
    try:
        value = SETTING.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return LOOPBACK
    if value not in HOSTS:
        raise ValueError("无效的 .local/web-host，请执行 ./sim web-host 127.0.0.1 或 0.0.0.0")
    return value


def set_host(host):
    if host not in HOSTS:
        raise ValueError("只支持 127.0.0.1 或 0.0.0.0")
    SETTING.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=SETTING.parent, mode="w", delete=False) as f:
        f.write(host + "\n")
    Path(f.name).replace(SETTING)


def service(action, robot):
    return subprocess.run(
        ["bash", "scripts/service.sh", action, "--robot", robot],
        cwd=ROOT,
        check=False,
        stderr=subprocess.DEVNULL if action == "running" else None,
    ).returncode


def main():
    parser = argparse.ArgumentParser(prog="./sim web-host", description=__doc__)
    parser.add_argument(
        "address", choices=HOSTS, nargs="?", help="保存地址并重新启动本工程已开启的后台实验台"
    )
    args = parser.parse_args()
    try:
        if args.address is None:
            print(configured_host())
            return
        set_host(args.address)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"实验台默认监听 {args.address}。已运行的前台会话需手动重启。", flush=True)
    if args.address == ALL:
        print("未设置登录验证。能访问端口的设备均可查看记录和控制仿真。", flush=True)
    failed = []
    for key in ROBOTS:
        if service("running", key) != 0:
            continue
        if service("stop", key) or service("serve", key):
            failed.append(key)
    if failed:
        parser.exit(1, f"设置已保存，以下后台实验台重启失败：{', '.join(failed)}\n")


if __name__ == "__main__":
    main()
