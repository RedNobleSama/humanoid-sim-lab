"""Fetch the pinned G1 model & policy without cloning either upstream repository."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".local/unitree"
MANIFEST = json.loads(Path(__file__).with_suffix(".lock.json").read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure(name, offline):
    spec = MANIFEST["files"][name]
    dest = CACHE / name
    if dest.is_file() and digest(dest) == spec["sha256"]:
        return 0
    if offline:
        raise RuntimeError(f"{name} 缺失或校验失败，请运行 ./sim setup")
    repo = spec["source"]
    rev = MANIFEST["revisions"][repo]
    url = f"https://raw.githubusercontent.com/unitreerobotics/{repo}/{rev}/{spec['path']}"
    dest.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(4):
        try:
            with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    with urlopen(url, timeout=50) as resp:
                        while chunk := resp.read(131072):
                            f.write(chunk)
                    f.flush()
                    if digest(tmp) != spec["sha256"]:
                        raise OSError(f"{name} SHA-256 不匹配")
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
            return 1
        except OSError as exc:
            if attempt == 3:
                raise RuntimeError(f"下载失败 {name}（{url}）: {exc}") from exc
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="仅校验本地文件")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = MANIFEST["files"]
        fetched = sum(pool.map(lambda name: ensure(name, args.offline), files))
    print(f"G1 资源已校验 {len(files)} 个，下载 {fetched} 个。")


if __name__ == "__main__":
    main()
