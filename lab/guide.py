"""从版本库中的 Markdown 同时生成终端清单、本机文档和离线开发手册。"""

import argparse
import re
from html import escape
from ipaddress import IPv4Address
from pathlib import Path
from urllib.parse import urljoin

from markdown_it import MarkdownIt

from robots import DEFAULT, get_robot

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "web"
REPO = "https://github.com/RedNobleSama/humanoid-sim-lab/blob/main/"
PAGES = {
    "plan": ("开发计划", "roadmap.md"),
    "log": ("开发记录", "development.md"),
    "lessons": ("学习教程", "lessons.md"),
    "robots": ("机型手册", "robots.md"),
    "isaac-sim": ("Isaac Sim", "isaac-sim.md"),
}
DOCS = {file: slug for slug, (_, file) in PAGES.items()}


def source(slug):
    return (ROOT / "docs" / PAGES[slug][1]).read_text(encoding="utf8")


def tasks(slug):
    """每份文档的第一张表是任务清单，使用 Markdown 解析器处理单元格。"""
    body = False
    cells = []
    for token in MarkdownIt().enable("table").parse(source(slug)):
        if token.type == "tbody_open":
            body = True
        if token.type == "tbody_close":
            return
        if body and token.type == "inline":
            cells.append(token.content)
        if body and token.type == "tr_close":
            yield cells
            cells = []


def validate(done, pending):
    completed = {item[0] for item in done}
    if not completed or len(completed) != len(done) or any(len(r) != 4 for r in done):
        raise ValueError("开发记录的编号或列数有误")
    seen = set(completed)
    for index, row in enumerate(pending, start=1):
        if len(row) != 7:
            raise ValueError(f"第 {index} 项计划应有七列")
        order, number, _, status, _, deps, _ = row
        if order != f"{index:02d}" or number in seen or not re.fullmatch(r"D\d+", number):
            raise ValueError(f"请检查 {number} 的编号和排序")
        dependencies = set(re.findall(r"D\d+", deps))
        if not dependencies <= seen:
            raise ValueError(f"{number} 的前置任务不存在或排在其后")
        if status == "可开始" and not dependencies <= completed:
            raise ValueError(f"{number} 还有前置任务未完成")
        if status == "等前项" and dependencies <= completed:
            raise ValueError(f"请更新 {number} 的就绪状态")
        seen.add(number)


def href(link, offline, address=None):
    # 仿真网页使用实际到达的网卡地址，保留各实验的端口、机型和锚点。
    if not offline and address and re.match(r"http://127\.0\.0\.1:89\d{2}/", link):
        return link.replace("127.0.0.1", str(IPv4Address(address)), 1)
    file, _, anchor = link.partition("#")
    if file in DOCS:
        if anchor:
            return ("#" if offline else f"/{DOCS[file]}#") + anchor
        return ("#" if offline else "/") + DOCS[file]
    if file == "../README.md" and not offline:
        return "/"
    if not file or "://" in link:
        return link
    return urljoin(REPO + "docs/", link)


def render(slug, offline=False, address=None):
    # 只读取固定的仓库文档，不接收用户输入的文件名或 Markdown。
    md = MarkdownIt().enable("table")
    tokens = md.parse(source(slug))
    for token in tokens:
        if token.type in ("td_open", "th_open") and token.attrs.pop("style", None):
            token.attrSet("class", "num")
        for child in token.children or ():
            if child.type == "link_open":
                url = href(child.attrGet("href"), offline, address)
                child.attrSet("href", url)
                if url.startswith("https://"):
                    child.attrSet("rel", "noreferrer")
    html = md.renderer.render(tokens, md.options, {})
    html = html.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>"
    )
    if slug == "plan":
        html = html.replace(
            '<div class="table"><table>',
            """
            <div class="filters" hidden>
              <label>查看任务<select id="status" aria-label="按状态筛选">
                <option>全部</option>
              </select></label>
              <input id="query" type="search" aria-label="搜索开发任务" placeholder="搜索编号、任务、依赖或验收标准">
              <output id="count" aria-live="polite"></output>
            </div>
            <div class="table"><table id="queue">""",
            1,
        )
    return f'<article id="{slug}">{html}</article>'


def page(slug="plan", *, offline=False, robot=None, address=None):
    title = "项目手册" if offline else PAGES[slug][0]
    links = []
    if not offline:
        spec = get_robot(robot or DEFAULT)
        links.append(f'<a href="/">{spec.key.upper()} 实验台</a>')
        links.append('<a href="/joint">关节实验</a>')
        links.append('<a href="/study">实验分析</a>')
        links.append('<a href="/replay">轨迹回放</a>')
        links.append('<a href="/regress">跨仿真</a>')
        if spec.student:
            links.append('<a href="/training">步态训练</a>')
            links.append('<a href="/stress">扰动实验</a>')
    for name, (label, _) in PAGES.items():
        current = ' aria-current="page"' if not offline and slug == name else ""
        links.append(f'<a href="{"#" if offline else "/"}{name}"{current}>{label}</a>')
    content = "".join(render(name, offline, address) for name in (PAGES if offline else (slug,)))
    if offline:
        style = f"<style>{(PUBLIC / 'guide.css').read_text()}</style>"
        script = f"<script>{(PUBLIC / 'guide.js').read_text()}</script>"
    else:
        style = '<link rel="stylesheet" href="/guide.css">'
        script = '<script src="/guide.js"></script>'
    html = f"""<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>人形机器人 · {escape(title)}</title>{style}</head>
<body><header><div><b>人形机器人实验室</b><nav>{"".join(links)}</nav></div></header>
<main>{content}</main>{script}</body></html>"""
    if not offline and robot:
        html = re.sub(
            r'href="(/[a-z-]*)(?=["#])', lambda m: m.group(0) + "?robot=" + spec.key, html
        )
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="同时显示已完成功能及复测命令")
    parser.add_argument("--html", type=Path, help="保存含全部开发记录、计划和教程的离线手册")
    args = parser.parse_args()
    done, pending = list(tasks("log")), list(tasks("plan"))
    validate(done, pending)
    print(f"已完成 {len(done)} 项 · 待开发 {len(pending)} 项")
    if args.all:
        for code, name, _, command in done:
            print(f"✓  {code}  {name}   {command.replace(chr(96), '')}")
    for order, code, priority, status, name, _, _ in pending:
        print(f"{order}  {code}  {priority}  {status}   {name}")
    if pending:
        print(f"\n{pending[0][1]} 验收标准   {pending[0][6]}")
    print("完整清单见 docs/roadmap.md，历史见 docs/development.md。")
    if args.html:
        if args.html.exists():
            parser.error(f"{args.html} 已存在，请换个文件名")
        args.html.parent.mkdir(exist_ok=True, parents=True)
        with args.html.open("x", encoding="utf8") as output:
            output.write(page(offline=True))
        print(f"已保存离线手册 {args.html}")


if __name__ == "__main__":
    main()
