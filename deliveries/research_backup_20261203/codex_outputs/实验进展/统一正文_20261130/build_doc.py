# -*- coding: utf-8 -*-
"""把本地 Markdown 主稿转换为飞书 XML（统一结构：方法与实验设置 / 实验总览 / 每日记录）。"""
import html
import re
from pathlib import Path

SRC = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展_每日更新.md")
OUT = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\统一正文_20261130\统一稿.xml")

DROP_PARAS = {
    "本段供用户审核后同步同一篇飞书《实验进展》，不是新建飞书文档。",
    "历史综合稿../实验进展_20261124.md保留，不覆盖。飞书尚未同步。",
    "同一篇飞书按日期更新；方法与协议集中保留，实验状态按查询日期记录。",
}
DROP_PREFIX = ("最新汇总（",)


def inline(text: str) -> str:
    stash = []

    def keep(m):
        stash.append(m.group(1))
        return "\x00%d\x00" % (len(stash) - 1)

    text = re.sub(r"\\\((.*?)\\\)", keep, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', text)

    def back(m):
        return "<latex>" + html.escape(stash[int(m.group(1))], quote=False) + "</latex>"

    return re.sub(r"\x00(\d+)\x00", back, text)


def table_html(rows):
    """rows: list of cell-lists; 第二行是 --- 分隔行，已剔除。"""
    ncol = len(rows[0])
    weights = [0.34] + [(0.66 / (ncol - 1))] * (ncol - 1) if ncol > 1 else [1.0]
    widths = [max(58, int(678 * w)) for w in weights]
    cols = "".join('<col width="%d"/>' % w for w in widths)
    head = rows[0]
    body = rows[1:]
    out = ['<table><colgroup>%s</colgroup><thead><tr>' % cols]
    for c in head:
        out.append('<th vertical-align="top"><p>%s</p></th>' % inline(c))
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>")
        for c in r:
            out.append('<td vertical-align="top"><p>%s</p></td>' % inline(c))
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def cells(line):
    s = line.strip().strip("|")
    return [x.strip() for x in s.split("|")]


def convert_blocks(lines, heading_map, label_as_bold, skip_sections):
    """把一段 Markdown 行转成 XML 片段。heading_map 把原标题映射为 (tag, 新标题) 或 None。"""
    out = []
    i = 0
    n = len(lines)
    skip_level = None
    while i < n:
        line = lines[i]
        s = line.rstrip()
        if not s.strip():
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            if skip_level is not None and level > skip_level:
                i += 1
                continue
            skip_level = None
            if title in skip_sections:
                skip_level = level
                i += 1
                continue
            key = (level, title)
            if key in heading_map:
                mapped = heading_map[key]
                if mapped is None:
                    i += 1
                    continue
                tag, new_title = mapped
                if tag == "pb":
                    out.append("<p><b>%s</b></p>" % inline(new_title))
                else:
                    out.append("<%s>%s</%s>" % (tag, inline(new_title), tag))
            elif label_as_bold and level >= 4:
                if level == 4 and "：" in title:
                    out.append("<h5>%s</h5>" % inline(title))
                else:
                    out.append("<p><b>%s</b></p>" % inline(re.sub(r"^[一二三四五六]、", "", title)))
            else:
                tag = "h%d" % min(level + 1, 9)
                out.append("<%s>%s</%s>" % (tag, inline(title), tag))
            i += 1
            continue

        m2 = re.match(r"^\$\$(.+)\$\$$", s.strip())
        if m2:
            out.append("<p><latex>%s</latex></p>" % html.escape(m2.group(1).strip(), quote=False))
            i += 1
            continue

        if s.strip() == "$$":
            i += 1
            buf = []
            while i < n and lines[i].strip() != "$$":
                buf.append(lines[i].strip())
                i += 1
            i += 1
            tex = " ".join(buf)
            out.append("<p><latex>%s</latex></p>" % html.escape(tex, quote=False))
            continue

        if s.strip().startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
            if rows:
                out.append(table_html(rows))
            continue

        if re.match(r"^\s*[-*]\s+", s):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i].strip()))
                i += 1
            out.append("<ul>" + "".join("<li>%s</li>" % inline(x) for x in items) + "</ul>")
            continue

        if re.match(r"^\s*\d+\.\s+", s):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i].strip()))
                i += 1
            out.append("<ol>" + "".join("<li>%s</li>" % inline(x) for x in items) + "</ol>")
            continue

        if s.strip() in DROP_PARAS or s.strip().lstrip("*").startswith(DROP_PREFIX):
            i += 1
            continue

        out.append("<p>%s</p>" % inline(s.strip()))
        i += 1
    return "".join(out)


def main():
    md = SRC.read_text(encoding="utf-8").splitlines()

    # 分段
    idx_daily = next(i for i, l in enumerate(md) if l.startswith("## 每日进展"))
    front = md[:idx_daily]
    daily = md[idx_daily + 1:]
    # 主稿在“每日进展”后重复粘了一遍实验总览，按日期起点截断，避免总览出现两次
    first_date = next(i for i, l in enumerate(daily) if re.match(r"^##\s+\d{4}-\d{2}-\d{2}$", l.strip()))
    daily = daily[first_date:]

    front_map = {
        (1, "实验进展"): None,
        (2, "一、研究目标与性能对标"): ("h2", "一、方法与实验设置"),
        (3, "1.1 研究目标"): ("h3", "1.1 研究目标"),
        (3, "1.2 四数据集性能对标与训练条件"): ("h3", "1.2 四数据集性能对标与训练条件"),
        (2, "二、方法设计"): None,
        (3, "2.1 SECNet骨干网络"): ("h3", "1.3 SECNet骨干网络"),
        (3, "2.2 cosine_near选点组件"): ("h3", "1.4 cosine_near选点组件"),
        (3, "2.3 双曲距离门控组件"): ("h3", "1.5 双曲距离门控组件"),
        (3, "2.4 组件融合"): ("h3", "1.6 组件融合"),
        (2, "三、已有实验结果"): None,
        (3, "3.1 N-Caltech101单窗实验结果"): ("h3", "1.7 单窗历史结果与评估口径"),
        (3, "3.2 结果分析与复现情况"): ("h4", "历史基线与组件的复现口径"),
        (2, "四、官方协议与本地实现对比"): ("h3", "1.8 与官方实现的协议对比"),
        (3, "4.1 单窗实验对比"): ("h4", "1.8.1 单窗实验对比"),
        (4, "网络结构"): ("pb", "网络结构"),
        (4, "训练与评估"): ("pb", "训练与评估"),
        (3, "4.2 全量实验对比"): ("h4", "1.8.2 全量实验对比"),
        (3, "4.3 实验结果的比较方式"): ("h4", "1.8.3 实验结果的比较方式"),
    }

    front_xml = convert_blocks(front, front_map, label_as_bold=False, skip_sections=set())

    daily_map = {}
    for l in daily:
        m = re.match(r"^##\s+(\d{4}-\d{2}-\d{2})$", l.strip())
        if m:
            daily_map[(2, m.group(1))] = ("h3", m.group(1))
    daily_map.update({
        (3, "当日进展"): ("h4", "当日进展"),
        (3, "实验结果与状态"): ("h4", "实验结果与状态"),
        (3, "方法与论文"): ("h4", "方法与论文"),
        (3, "结论与下一步"): ("h4", "结论与下一步"),
        # 11月30日的层级整理
        (4, "一、轻量实验结果汇总"): ("h5", "轻量实验结果汇总"),
        (4, "二、新增组件的论文与方法"): ("pb", "新增组件的论文与方法"),
        (4, "三、全量实验与下一步"): ("h5", "全量实验与下一步"),
        (5, "已完成最终复评"): ("pb", "已完成最终复评"),
        (5, "ECE、ACPE与AttenFeed最终复评"): ("pb", "ECE、ACPE与AttenFeed最终复评"),
        (5, "已停止，最终复评待汇总"): ("pb", "已停止，最终复评待汇总"),
        (5, "最后回传仍在训练"): ("pb", "最后回传仍在训练"),
        (5, "其他记录"): ("pb", "其他记录"),
    })
    # 11月30日的六个组件（原为 #####）
    comp = {
        "PointEvent：ECE事件坐标编码", "PointEvent：ACPE局部时空编码",
        "AttenFeed：将非线性变换放入注意力聚合", "GSPoint：修正邻域图连接",
        "PointGP：用几何关系引导邻域聚合", "MambaOut：门控卷积替换局部MLP",
    }
    for c in comp:
        daily_map[(5, c)] = ("h5", c)

    daily_xml = convert_blocks(daily, daily_map, label_as_bold=True,
                               skip_sections={"产物", "本地产物"})

    overview = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\实验总览.md").read_text(encoding="utf-8").splitlines()
    ov_map = {
        (1, "实验总览｜截至2026年11月30日已回传信息"): None,
        (2, "轻量实验"): ("h3", "2.1 轻量实验"),
        (2, "全量实验"): ("h3", "2.2 全量实验"),
        (2, "后续计划"): ("h3", "2.3 后续计划"),
    }
    ov_xml = convert_blocks(overview, ov_map, label_as_bold=False, skip_sections=set())

    intro = "<p>同一篇飞书按日期更新。方法与协议集中在第一部分，当前状态见第二部分实验总览，历史日期保留当时信息。</p>"
    xml = intro + front_xml + '<h2>二、实验总览</h2>' + ov_xml + '<h2>三、每日记录</h2>' + daily_xml
    xml = xml.replace("见文首实验总览", "见第二部分实验总览")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(xml, encoding="utf-8")

    # 分块输出，便于分段写入飞书
    mark_s2 = "<h2>二、实验总览</h2>"
    mark_s3 = "<h2>三、每日记录</h2>"
    mark_28 = "<h3>2026-11-28</h3>"
    a = xml.index(mark_s2)
    b = xml.index(mark_s3)
    c = xml.index(mark_28)
    parts = [xml[:a], xml[a:b], xml[b:c], xml[c:]]
    for i, part in enumerate(parts, 1):
        (OUT.parent / ("0%d.xml" % i)).write_text(part, encoding="utf-8")
        print("part%d" % i, len(part))

    # 结构检查
    tags = re.findall(r"<h([2-6])[^>]*>(.*?)</h\1>", xml)
    for t, txt in tags:
        print("  " * (int(t) - 2) + t + " " + re.sub(r"<[^>]+>", "", txt))
    print("len", len(xml), "tables", xml.count("<table>"), "latex", xml.count("<latex>"))


if __name__ == "__main__":
    main()

