"""Fetch only the pinned model dependencies needed by the local experiments."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def resources(isaac):
    if isaac:
        manifest = json.loads((ROOT / "isaac/assets.lock.json").read_text())
        for name, sha in manifest["files"].items():
            yield ROOT / ".local/isaac-assets" / name, sha, f"{manifest['source']}/{name}"
    else:
        manifest = json.loads(Path(__file__).with_suffix(".lock.json").read_text())
        for name, spec in manifest["files"].items():
            repo = spec["source"]
            rev = manifest["revisions"][repo]
            url = f"https://raw.githubusercontent.com/unitreerobotics/{repo}/{rev}/{spec['path']}"
            yield ROOT / ".local/unitree" / name, spec["sha256"], url


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure(item, offline, install_command):
    dest, expected, url = item
    if dest.is_file() and digest(dest) == expected:
        return 0
    if offline:
        raise RuntimeError(f"{dest.name} 缺失或校验失败，请运行 ./sim {install_command}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(4):
        try:
            with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    with urlopen(url, timeout=90) as resp:
                        while chunk := resp.read(131072):
                            f.write(chunk)
                    f.flush()
                    if digest(tmp) != expected:
                        raise OSError(f"{dest.name} SHA-256 不匹配")
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
            return 1
        except (OSError, HTTPException) as exc:
            if attempt == 3:
                raise RuntimeError(f"下载失败 {dest.name}（{url}） {exc}") from exc
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="仅校验本地文件")
    parser.add_argument("--isaac", action="store_true", help="准备 Isaac Lab 需要的 USD 依赖")
    args = parser.parse_args()
    files = list(resources(args.isaac))
    command = "setup-lab" if args.isaac else "setup"
    with ThreadPoolExecutor(max_workers=5) as pool:
        fetched = sum(pool.map(lambda item: ensure(item, args.offline, command), files))
    label = "Isaac Lab" if args.isaac else "G1"
    print(f"{label} 资源已校验 {len(files)} 个，下载 {fetched} 个。")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
