"""按采样时间查看 walk 记录。只读历史数据，旧版 CSV 没有姿态时只显示已有数值。"""

import argparse
import csv
import io
import json
from functools import lru_cache
from pathlib import Path

from isaac.measure import pose
from robots import DEFAULT, add_robot, get_robot

from . import archive, geometry, trained
from .trace import CONTACT_N, Sampler, parse

PUBLIC = archive.ROOT / "web"
DEMOS = {
    "walk": ("前进 0.50 m/s", 0.5, 300, True),
    "stand": ("原地站立", 0.0, 150, True),
    "drop": ("全部撤力", 0.0, 50, False),
}


LEARNED = {"first": "学生策略 · 第 1 轮", "student": "学生策略 · 最终步态"}


def from_training(key, robot=DEFAULT):
    get_robot(robot).validate(student=True)
    root = trained.folder("latest", robot)
    path = trained.checked(root, key + ".csv", robot)
    with path.open(newline="", encoding="utf-8-sig") as f:
        return parse(f, geometry.joint_names(robot), robot=robot), LEARNED[key] + " · " + root.name


def from_stress(key, robot=DEFAULT):
    from . import stress

    parts = key.split("-", 3)
    if len(parts) not in (3, 4):
        raise ValueError("扰动样例名称无效")
    _, code, actor, *run = parts
    path, seed = stress.sample(code, actor, run[0] if run else "latest", robot)
    name = "学生" if actor == "student" else "专家"
    with path.open(newline="", encoding="utf-8-sig") as f:
        return parse(
            f, geometry.joint_names(robot), robot=robot
        ), f"{stress.CONDITIONS[code].label} · {name} · 种子 {seed}"


def ids():
    return [key for key in archive.directory_ids() if "-walk-" in key]


def catalog(robot=None):
    result = []
    for key in ids():
        try:
            info = archive.manifest(key)
            p = info["parameters"]
            profile = get_robot(p.get("robot", DEFAULT))
            if robot is not None and robot != profile.key:
                continue
            label = "全部撤力" if p["passive"] else f"前向 {p['speed']:g} m/s"
            if p["yaw"] or p["lateral"]:
                label += f" · 侧向 {p['lateral']:g} m/s · 转向 {p['yaw']:g} rad/s"
            label = f"{profile.label} · {label} · {p['seconds']:g} s"
            if "trace_version" not in info.get("protocol", {}):
                label += " · 旧版"
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            label = "无法读取清单"
        result.append({"key": key, "label": label})
    if get_robot(robot or DEFAULT).student and trained.index(robot or DEFAULT):
        result.extend({"key": k, "label": title} for k, title in LEARNED.items())
    return result


def from_archive(key, robot=None):
    if key == "latest":
        options = (
            ids()
            if robot is None
            else [item["key"] for item in catalog(robot) if "-walk-" in item["key"]]
        )
        if not options:
            raise ValueError("还没有步态归档，请先执行 ./sim record walk")
        key = options[0]
    if not archive.RUN_ID.fullmatch(key) or "-walk-" not in key:
        raise ValueError("回放只接受 walk 记录，请用 ./sim records 核对编号")
    info = archive.read(key)
    spec = get_robot(info["parameters"].get("robot", DEFAULT))
    if robot is not None and robot != spec.key:
        raise ValueError(f"这条记录属于 {spec.label}，请核对所选机型")
    path = archive.STORE / key / "trace.csv"
    with path.open(newline="", encoding="utf-8-sig") as f:
        data = parse(f, geometry.joint_names(spec.key), robot=spec.key)
    if data.version > 1:
        hashes = info["environment"]["assets_sha256"]
        files = json.loads(spec.manifest.read_text())["files"]
        for name in files:
            if name.endswith(".xml") and hashes.get(name) != archive.digest(spec.assets / name):
                raise ValueError(f"归档与本机的 {spec.label} 模型版本不一致，无法还原三维姿态")
        if (
            not isinstance(info.get("protocol"), dict)
            or info["protocol"].get("trace_version") != data.version
        ):
            raise ValueError("清单与 CSV 的采样版本不一致")
    return data, key


@lru_cache(maxsize=24)
def demo(key, robot_key=DEFAULT):
    """无归档也能学习。教学样例用独立实例现场采集，不写入历史。"""
    label, speed, count, active = DEMOS[key]
    return rollout(robot_key, speed, count, active), "教学样例 · " + label


def rollout(robot_key, speed, count, active=True):
    """每次从独立初态起步，回放与双机对照共用采样协议。"""
    from .robot import Robot

    robot = Robot(robot=robot_key)
    sampler = Sampler(robot)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(sampler.header)
    for _ in range(count):
        robot.step((speed, 0, 0), active=active)
        writer.writerow(sampler.sample(active=active))
    stream.seek(0)
    return parse(stream, robot.names, robot=robot_key)


def first_fall(data):
    """逐帧复用跨仿真的跌倒判据。v1 没有基座朝向，不能完整判定。"""
    spec = get_robot(data.robot)
    if data.version > 1:
        for index, frame in enumerate(data.frames):
            w, x, y, z = frame["quat"]
            _, _, height, _, up = pose(frame["position"], (x, y, z, w))
            if height < spec.fall_height or up < 0.5:
                return index
    return None


def stress_issue(data):
    """直接从回放帧复算首次异常，不把终点距离判据套到中途采样上。"""
    from .disturbance import trace_score

    measured = trace_score(data)
    failure = measured["failure_s"]
    if failure is None:
        return {}
    return {"failure": data.locate(failure), "failureReason": measured["failure_reason"]}


def payload(data, title, *, at=None, joint=None, stress=False):
    spec = get_robot(data.robot)
    return {
        "robot": spec.key,
        "label": spec.label,
        "layout": geometry.layout(spec.key),
        "title": title,
        "version": data.version,
        "names": data.names,
        "frames": data.frames,
        "index": data.locate(at),
        "fall": first_fall(data),
        **(stress_issue(data) if stress else {}),
        "joint": data.names.index(joint or spec.knees[0]),
        "limit": CONTACT_N,
        "poses": geometry.poses(data.frames, spec.key) if data.version > 1 else None,
    }


def for_web(key, robot=None):
    # HTTP 入口仅接受固定教学样例或校验过的本地编号，绝不将 URL 解释为文件名。
    if key.startswith("stress-"):
        data, title = from_stress(key, robot or DEFAULT)
    elif key in LEARNED:
        data, title = from_training(key, robot or DEFAULT)
    else:
        data, title = demo(key, robot or DEFAULT) if key in DEMOS else from_archive(key, robot)
    record = payload(data, title, stress=key.startswith("stress-"))
    if (key.startswith("stress-") or key == "first") and record["fall"] is not None:
        record["index"] = record["fall"]
    return record


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def page(content=None, *, robot=DEFAULT):
    spec = get_robot(content["robot"] if content else robot)
    html = (PUBLIC / "replay.html").read_text()
    html = html.replace("__LABEL__", spec.label).replace("__AXES__", str(spec.axes))
    html = html.replace("__ROBOT__", spec.key)
    if content is None:
        return html.replace("<!--OFFLINE-->", "").replace('href="/"', f'href="/?robot={spec.key}"')
    css = (PUBLIC / "replay.css").read_text()
    html = html.replace('<link rel="stylesheet" href="/replay.css" />', f"<style>{css}</style>")
    for script in ("pose", "replay"):
        code = (PUBLIC / f"{script}.js").read_text()
        html = html.replace(f'<script src="/{script}.js"></script>', f"<script>{code}</script>")
    html = html.replace('<a href="/">返回实验台</a>', "<span>离线回放</span>")
    model = geometry.meshes(spec.key) if content["poses"] else None
    return html.replace(
        "<!--OFFLINE-->",
        f'<script type="application/json" id="record">{encode(content)}</script>'
        f'<script type="application/json" id="model">{encode(model)}</script>',
    )


def summary(data, title, index, joint=None):
    f = data.frames[index]
    x, y, z = f["position"]
    print(
        f"{get_robot(data.robot).label}  {title}   v{data.version}   第 {index + 1} / {len(data.frames)} 帧   {f['t']:.2f} s"
    )
    print(f"基座位置 (m)  X {x:.6f}   Y {y:.6f}   Z {z:.6f}")
    if data.version > 1:
        print("基座四元数 wxyz   " + "  ".join(f"{v:.7f}" for v in f["quat"]))
        if f["feet"] is None:
            print(f"物理后端 {f['backend']}，未采集足底法向力")
        else:
            left, right = f["feet"]
            print(f"足底法向力   左 {left:.2f} N   右 {right:.2f} N   接触判据 > {CONTACT_N:g} N")
        print("关节                           实测 rad    目标 rad   电机力矩 N·m")
    else:
        print("旧版 CSV 没有基座朝向、目标角、力矩与足底接触，仅展示原始数据。")
        print("关节                           实测 rad")
    for i, name in enumerate(data.names):
        if joint and name != joint:
            continue
        line = f"{name:<28} {f['q'][i]:10.6f}"
        if data.version > 1:
            target = f"{f['target'][i]:10.6f}" if f["active"] else "      关闭"
            line += f"  {target}  {f['effort'][i]:10.5f}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim replay")
    parser.add_argument(
        "source",
        nargs="?",
        default="latest",
        help="最近的 walk、完整编号、CSV 路径、first 或 student",
    )
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--at", type=float, help="选择最接近的采样时刻，默认第 1 秒或短记录的末帧"
    )
    location.add_argument("--last", action="store_true", help="定位到末帧")
    parser.add_argument("--joint", help="按模型名称选择关节，如 left_knee_joint")
    parser.add_argument("--html", type=Path, help="保存可离线旋转、拖动的回放页面")
    add_robot(parser, default=None)
    args = parser.parse_args()
    try:
        stress = args.source.startswith("stress-") and not args.source.lower().endswith(".csv")
        if args.source in DEMOS:
            data, title = demo(args.source, args.robot or DEFAULT)
        elif stress:
            data, title = from_stress(args.source, args.robot or DEFAULT)
        elif args.source in LEARNED:
            data, title = from_training(args.source, args.robot or DEFAULT)
        elif args.source.lower().endswith(".csv"):
            path = Path(args.source)
            with path.open(newline="", encoding="utf-8-sig") as f:
                data = parse(f, robot=args.robot)
            title = path.name
        else:
            data, title = from_archive(args.source, args.robot)
        if args.robot and args.robot != data.robot:
            raise ValueError("所选机型与记录不符")
        at = data.frames[-1]["t"] if args.last else args.at
        if args.joint and args.joint not in data.names:
            raise ValueError(f"关节名无效，去掉 --joint 可查看全部 {len(data.names)} 个名称")
        summary(data, title, data.locate(at), args.joint)
        if args.html:
            if args.html.exists():
                raise ValueError("输出文件已存在，请换一个文件名")
            content = payload(data, title, at=at, joint=args.joint, stress=stress)
            html = page(content)
            args.html.parent.mkdir(exist_ok=True, parents=True)
            with args.html.open("x", encoding="utf8") as stream:
                stream.write(html)
            print(f"已保存离线回放 {args.html}")
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        parser.exit(1, f"无法回放。{exc}\n")


if __name__ == "__main__":
    main()
