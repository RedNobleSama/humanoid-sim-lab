"""单测使用人工序列，训练与评估另在 Isaac Lab 环境实跑。"""

import math

import numpy as np
import pytest

from isaac import cartpole, episodes


def test_exclude_later_episodes_and_count_last_reward():
    frames = np.zeros((episodes.LIMIT, 2, len(episodes.TRACE)))
    frames[:, :, -1] = 1
    frames[0, 0, 1] = math.pi * 2
    frames[1, 0, 1] = math.pi
    frames[1, 0, -1] = -2
    frames[2:, 0, :] = np.nan
    done = np.zeros((episodes.LIMIT, 2), dtype=bool)
    done[-1] = True
    done[1, 0] = True
    failed = done.copy()
    failed[-1] = False
    (first, trace), (second, _) = episodes.first_episodes(101, frames, done, failed)
    assert first["return"] == -1 and first["upright"] == 0.5
    assert len(trace) == 2 and not first["completed"] and first["steps"] == 2
    assert second["completed"] and second["steps"] == episodes.LIMIT and second["return"] == 300
    mean = episodes.summary([first, second])
    assert mean["steps"] == {"mean": 151, "std": 149}
    assert mean["completed"] == 1
    assert episodes.paired([first], [dict(first, **{"return": 0})])["better"] == 1
    with pytest.raises(ValueError, match="初始状态"):
        episodes.paired([first], [dict(first, w0=-1)])


def test_no_timeout_counted_as_success_when_out_of_bounds():
    frames = np.zeros((episodes.LIMIT, 1, len(episodes.TRACE)))
    done = np.zeros((episodes.LIMIT, 1), dtype=bool)
    with pytest.raises(ValueError, match="终点"):
        list(episodes.first_episodes(101, frames, done, done))
    done[-1] = True
    record, _ = next(episodes.first_episodes(101, frames, done, done))
    assert not record["completed"]
    frames[45, 0, 0] = np.inf
    with pytest.raises(ValueError, match="非有限"):
        list(episodes.first_episodes(101, frames, done, done))


def test_checkpoint_filter_and_paths(tmp_path, monkeypatch):
    base = tmp_path / "runs"
    monkeypatch.setattr(cartpole, "BASE", base)
    with pytest.raises(ValueError, match="先执行"):
        cartpole.local_checkpoint("latest")
    model = base / "trial" / "model_59.pt"
    model.parent.mkdir(parents=True)
    model.touch()
    outside = tmp_path / "model_149.pt"
    outside.touch()
    link = model.with_name("model_149.pt")
    link.symlink_to(outside)
    assert cartpole.local_checkpoint("latest") == cartpole.local_checkpoint(str(model)) == model
    for bad in (link, outside):
        with pytest.raises(ValueError):
            cartpole.local_checkpoint(str(bad))


def test_adam_steps_consistency():
    state = {k: {"step": 3000} for k in [0, 1, 2]}
    ckpt = {"optimizer_state_dict": {"state": state}}
    assert cartpole.adam_steps(ckpt) == 3000
    state[1]["step"] = 40
    with pytest.raises(ValueError, match="更新计数"):
        cartpole.adam_steps(ckpt)
