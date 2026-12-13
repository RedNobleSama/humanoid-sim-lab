"""计划的任务、依赖和本地链接在同一次测试里核对。"""

import re
from html.parser import HTMLParser

import pytest

from lab import guide


def test_project_tasks_are_unique_and_in_dependency_order():
    done = list(guide.tasks("log"))
    future = list(guide.tasks("plan"))
    guide.validate(done, future)
    assert all(all(row) for row in done + future)


def test_plan_rejects_unknown_or_unfinished_dependencies():
    done = [["D01", "基础", "内容", "验证"]]
    row = ["01", "D02", "P1", "可开始", "任务", "D01", "验证"]
    guide.validate(done, [row])
    for column, value in [(1, "D01"), (0, "03"), (5, "D99"), (3, "等前项")]:
        bad = row.copy()
        bad[column] = value
        with pytest.raises(ValueError):
            guide.validate(done, [bad])
    following = ["02", "D03", "P2", "可开始", "后续", "D02", "验证"]
    with pytest.raises(ValueError):
        guide.validate(done, [row, following])


class CurrentLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("aria-current") == "page":
            self.current.append(attrs["href"])


def test_offline_handbook_links_and_contents():
    html = guide.page(offline=True)
    ids = set(re.findall(r' id="([^"]+)"', html))
    assert "<script src=" not in html and '<link rel="stylesheet"' not in html
    assert set(guide.PAGES).issubset(ids)
    assert set(re.findall(r'href="#([^"]+)"', html)).issubset(ids)
    assert 'href="/' not in html and 'href="../' not in html
    assert 'id="queue"' in html
    for slug in guide.PAGES:
        rendered = guide.page(slug)
        links = CurrentLinks()
        links.feed(rendered)
        assert links.current == [f"/{slug}"]
        assert 'href="../' not in rendered
        assert "://github.com/RedNobleSama/" in rendered or 'href="/lessons"' in rendered
    with pytest.raises(KeyError):
        guide.page("../.git/config")


def test_machine_context_survives_navigation():
    for key in ("g1", "t1", "n1"):
        html = guide.page("lessons", robot=key)
        for path in ("", "lessons", "regress", "joint", "replay", "plan"):
            assert f'href="/{path}?robot={key}"' in html
        assert ('href="/training?robot=' in html) == (key in ("g1", "t1"))
        assert ('href="/stress?robot=' in html) == (key == "g1")
        assert all(f'id="lesson-{i}"' in html for i in range(1, 15))
