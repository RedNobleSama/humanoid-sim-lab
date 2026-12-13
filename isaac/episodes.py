"""倒立摆评估的纯数据部分，可在不安装训练环境时验证。"""

import csv
import json
import math
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np

from lab import archive

HZ = 60
LIMIT = 5 * HZ
SEEDS = (101, 202, 303, 404)
COUNT = 16
FIELDS = ("seed", "env", "return", "steps", "completed", "upright", "x0", "theta0", "v0", "w0")
TRACE = ("cart_m", "pole_rad", "v_m_s", "w_rad_s", "force_N", "reward")


def first_episodes(seed, samples, ends, failures):
    """每行是决策前的状态和该步的回报。保留首次终止步，剔除自动重置后的样本。"""
    n, batch, width = samples.shape
    if (
        width != len(TRACE)
        or not 1 <= n <= LIMIT
        or ends.shape != (n, batch)
        or failures.shape != ends.shape
    ):
        raise ValueError("轨迹与终止信号维度不一致")
    for slot in range(batch):
        indices = np.flatnonzero(ends[:, slot])
        if not len(indices):
            raise ValueError("缺少回合终点")
        steps = int(indices[0]) + 1
        finished = not bool(failures[steps - 1, slot])
        if finished and steps != LIMIT:
            raise ValueError("回合提前结束但未标记越界")
        rows = samples[:steps, slot].astype(float)
        if not np.isfinite(rows).all():
            raise ValueError("回合含非有限值")
        # 绕完整一圈后杆也会短暂经过竖直姿态。任务奖励仍按原始角度计算。
        angle = np.arctan2(np.sin(rows[:, 1]), np.cos(rows[:, 1]))
        upright = float(np.mean(np.abs(angle) <= math.radians(15)))
        values = (
            seed,
            slot,
            float(rows[:, -1].sum()),
            steps,
            finished,
            upright,
            *rows[0, :4].tolist(),
        )
        yield dict(zip(FIELDS, values, strict=True)), rows


def summary(records):
    def stats(key):
        data = [r[key] for r in records]
        return {"mean": fmean(data), "std": pstdev(data)}

    return {
        "episodes": len(records),
        "completed": sum(r["completed"] for r in records),
        **{key: stats(key) for key in ("return", "steps", "upright")},
    }


def paired(first, second):
    diff = []
    for a, b in zip(first, second, strict=True):
        if any(a[k] != b[k] for k in ("seed", "env", "x0", "theta0", "v0", "w0")):
            raise ValueError("两组的回合顺序或初始状态不同")
        diff.append(b["return"] - a["return"])
    return {
        "mean": fmean(diff),
        "std": pstdev(diff),
        "better": sum(x > 0 for x in diff),
        "worse": sum(x < 0 for x in diff),
        "equal": diff.count(0.0),
    }


def save_evaluation(folder, results, metadata):
    """摘要保留全精度，报告只为画图压缩横坐标和杆角。"""
    view = []
    stats = []
    previous = None
    with (
        (folder / "episodes.csv").open("x", newline="") as fp,
        (folder / "trace.csv").open("x", newline="") as trace,
    ):
        writer = csv.writer(fp)
        raw = csv.writer(trace)
        writer.writerow(["iterations", *FIELDS])
        raw.writerow(["iterations", "seed", "env", "step", *TRACE])
        for iterations, episodes in results:
            records = [r for r, _ in episodes]
            if [(r["seed"], r["env"]) for r in records] != [
                (s, i) for s in SEEDS for i in range(COUNT)
            ]:
                raise ValueError("评估缺少回合或存在重复")
            group = {"iterations": iterations, **summary(records)}
            if previous is not None:
                group["delta"] = paired(previous, records)
            previous = records
            stats.append(group)
            curves = []
            for record, rows in episodes:
                writer.writerow([iterations, *[record[k] for k in FIELDS]])
                raw.writerows(
                    [iterations, record["seed"], record["env"], i, *row]
                    for i, row in enumerate(rows.tolist())
                )
                curves.append(
                    {
                        "score": record["return"],
                        "completed": record["completed"],
                        "cart": rows[:, 0].round(5).tolist(),
                        "pole": np.rad2deg(rows[:, 1]).round(3).tolist(),
                    }
                )
            view.append({**group, "curves": curves})
    meta = {
        **metadata,
        "hz": HZ,
        "seeds": SEEDS,
        "batch": COUNT,
        "groups": stats,
        "checksums": {k: archive.digest(folder / k) for k in ("episodes.csv", "trace.csv")},
    }
    (folder / "summary.json").write_text(
        json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    data = {"groups": view, "seeds": SEEDS, "batch": COUNT, "hz": HZ, "limit": LIMIT}
    html = Path(__file__).with_name("cartpole.html").read_text()
    html = html.replace("__THEME__", (archive.ROOT / "web/study.css").read_text())
    html = html.replace("__SCRIPT__", (archive.ROOT / "web/cartpole.js").read_text())
    html = html.replace(
        "__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    )
    (folder / "report.html").write_text(html)
    return stats
