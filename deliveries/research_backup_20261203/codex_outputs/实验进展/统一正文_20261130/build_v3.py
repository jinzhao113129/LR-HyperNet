# -*- coding: utf-8 -*-
"""按结束日期重组《实验进展》：每天只保留当天结束实验的一张结果表。"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_doc import convert_blocks  # noqa: E402

SRC = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展_每日更新.md")
OV = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\统一正文_20261130\总览_v3.md")
OUT = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\统一正文_20261130")
HEAD = ["实验", "结束轮次／原因", "训练期间最好", "best Raw", "best EMA", "last Raw", "last EMA"]


def table(rows):
    out = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * (len(HEAD) - 1) + "---:|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return out


P_2316 = [
    "**当日进度**",
    "",
    "融合训练仍在进行：截至当日23:32为第31轮，第30轮raw测试60.921%，是当时最好值。当日没有实验结束，不列结果表。",
    "",
    "全量双曲门控处于交付准备，当日没有全量成绩。",
    "",
    "融合配置：train3596/test934、10240点、batch4/累积8、增强3、EMA0.999、seed42，最多300轮、patience20。常规验证为raw；best/last当时均已保存。",
    "",
]

P_2401 = [
    "**当日进度**",
    "",
    "融合训练当日四次查询：13:29第51轮，最好raw 64.454%；15:42第56轮，65.846%；19:18第64轮，66.809%；23:03完成67轮、第68轮进行中，最好值仍为66.809%。当日没有实验结束，不列结果表。",
    "",
    "23:03最近完成轮次测试为63.812%；日志显示连续7轮未刷新，尚未触发20轮早停。66.809%是训练过程raw最好值，还没有固定推理条件复评，不是最终成绩。",
    "",
    "该值高于历史门控日志66.06%，但micro-batch和评估随机状态未完全匹配，不能直接认定稳定融合增益。",
    "",
]

P_2501 = [
    "**融合收尾与CSA接续**",
    "",
    "按用户决定停止融合训练。已完成70轮，第71轮未完成；训练日志raw最好值为66.809%，对应第60轮。best和last权重均已保存并另行备份。当日结束的实验只有这一项：",
    "",
] + table([["门控＋cosine_near", "完成70／手动停止", "66.809", "待回收", "待回收", "待回收", "待回收"]]) + [
    "",
    "融合结果仍需按固定推理条件比较，不将日志66.809%与历史66.06%的差值直接认定为稳定融合收益。",
    "",
    "CSA已启动单组双曲版本，使用GPU0，batch8、累积4，计划100轮、patience15，不叠加双曲门控或cosine_near。截至11月25日18:57，已完成38轮，第39轮进行中；raw最好60.814%，出现在第38轮。此处为当时进度，不是最终结果。",
    "",
]

P_2601 = [
    "**CSA单组件快测完成**",
    "",
    "CSA于02:12完成第69轮后触发15轮无提升早停，进程正常退出。当日结束的实验只有这一项：",
    "",
] + table([["CSA独立组件", "69／早停", "61.670", "待回收", "待回收", "待回收", "待回收"]]) + [
    "",
    "训练日志raw最好准确率为61.670%，出现在第54轮；最后一轮61.028%。best和last均已保存。",
    "",
    "这是单种子、batch8/累积4的独立CSA实验，不叠加双曲门控或G16。61.670%是训练期间验证日志值，不等于固定推理条件复评结果；raw/EMA的固定种子预测需单独汇总。没有匹配对照前，不把它与历史门控66.06%或cosine_near 63.597%的差值作为组件增益。",
    "",
]

P_2801 = [
    "**历史结果回收**",
    "",
    "本次补齐Token、Muon、PDSA、辅助监督与IMP双分支的最终复评，四项权重成绩已更新到第二部分总览对应行。回传材料没有给出各项的准确结束日期，因此本日不列结果表，也不把11月28日这个整理日期当作结束日。",
    "",
]

P_3001 = [
    "### 实验结果与状态",
    "",
    "**ECE、ACPE与AttenFeed最终复评补齐**",
    "",
    "本次补齐ECE、ACPE与AttenFeed的best Raw、best EMA、last Raw、last EMA四项成绩，已更新总览对应行。三项分别在64、41、49轮因连续15轮无提升早停。回传没有给出结束时间，结束日期仍标待核对，因此不在任何一天列结果表。",
    "",
    "当日没有已核实结束的实验，不列结果表。GSPoint、PointGP、MambaOut与Lorentz仍在训练，本次没有新增回传，不重复展示旧进度。",
    "",
]


def patch(lines, start, end, new):
    i = next(k for k, l in enumerate(lines) if l.strip() == start)
    j = next(k for k, l in enumerate(lines) if k > i and l.strip() == end)
    return lines[:i] + new + lines[j:]


def main():
    md = SRC.read_text(encoding="utf-8").splitlines()
    front = md[: next(i for i, l in enumerate(md) if l.startswith("## 每日进展"))]
    front = [
        l.replace("| **66.809%** | 训练日志raw最好值；已停止，待固定条件复评 |",
                  "| **66.809%** | 训练日志raw最好值；11月25日停止，待固定条件复评 |")
        for l in front
    ]

    daily = md[next(i for i, l in enumerate(md) if l.startswith("## 每日进展")) + 1:]
    daily = daily[next(i for i, l in enumerate(daily) if re.match(r"^## \d{4}-", l)):]

    blocks, cur = {}, None
    for l in daily:
        m = re.match(r"^## (\d{4}-\d{2}-\d{2})$", l.strip())
        if m:
            cur = m.group(1)
            blocks[cur] = [l]
        else:
            blocks[cur].append(l)

    blocks["2026-11-23"] = patch(blocks["2026-11-23"], "#### 当日实验结果", "### 方法与论文", P_2316)
    blocks["2026-11-24"] = patch(blocks["2026-11-24"], "#### 当日实验结果", "#### 全量与对标", P_2401)
    blocks["2026-11-25"] = patch(blocks["2026-11-25"], "#### 融合收尾与CSA接续",
                                 "以下为当日论文笔记与数据集调研。", P_2501)
    blocks["2026-11-26"] = patch(blocks["2026-11-26"], "#### CSA单组件快测完成",
                                 "#### TORE式近期历史快测", P_2601)
    blocks["2026-11-28"] = patch(blocks["2026-11-28"], "#### 历史结果回收", "#### 新快测准备状态", P_2801)
    blocks["2026-11-30"] = patch(blocks["2026-11-30"], "### 实验结果与状态", "### 方法与论文", P_3001)

    daily = [l for d in sorted(blocks) for l in blocks[d]]
    # 统一组件三问标签（主稿中 TORE/EST/EV-VGCNN 仍写“方法。”“对我们的启示。”）
    daily = [l.replace("**方法。**", "**原文方法：**").replace("**对我们的启示。**", "**我们的借鉴：**")
             for l in daily]

    front_map = {
        (1, "实验进展"): None,
        (2, "一、研究目标与性能对标"): ("h2", "一、方法与实验设置"),
        (2, "二、方法设计"): None,
        (2, "三、已有实验结果"): None,
        (2, "四、官方协议与本地实现对比"): ("h3", "1.8 与官方实现的协议对比"),
        (3, "1.1 研究目标"): ("h3", "1.1 研究目标"),
        (3, "1.2 四数据集性能对标与训练条件"): ("h3", "1.2 四数据集性能对标与训练条件"),
        (3, "2.1 SECNet骨干网络"): ("h3", "1.3 SECNet骨干网络"),
        (3, "2.2 cosine_near选点组件"): ("h3", "1.4 cosine_near选点组件"),
        (3, "2.3 双曲距离门控组件"): ("h3", "1.5 双曲距离门控组件"),
        (3, "2.4 组件融合"): ("h3", "1.6 组件融合"),
        (3, "3.1 N-Caltech101单窗实验结果"): ("h3", "1.7 单窗历史结果与评估口径"),
        (3, "3.2 结果分析与复现情况"): ("h4", "历史基线与组件的复现口径"),
        (3, "4.1 单窗实验对比"): ("h4", "1.8.1 单窗实验对比"),
        (4, "网络结构"): ("pb", "网络结构"),
        (4, "训练与评估"): ("pb", "训练与评估"),
        (3, "4.2 全量实验对比"): ("h4", "1.8.2 全量实验对比"),
        (3, "4.3 实验结果的比较方式"): ("h4", "1.8.3 实验结果的比较方式"),
    }
    front_xml = convert_blocks(front, front_map, label_as_bold=False, skip_sections=set())

    daily_map = {(3, "当日进展"): ("h4", "当日进展"),
                 (3, "实验结果与状态"): ("h4", "实验结果与状态"),
                 (3, "方法与论文"): ("h4", "方法与论文"),
                 (3, "结论与下一步"): ("h4", "结论与下一步"),
                 (4, "二、新增组件的论文与方法"): ("pb", "新增组件的论文与方法"),
                 (4, "三、全量实验与下一步"): ("h5", "全量实验与下一步")}
    for d in blocks:
        daily_map[(2, d)] = ("h3", d)
    for c in ["PointEvent：ECE事件坐标编码", "PointEvent：ACPE局部时空编码",
              "AttenFeed：将非线性变换放入注意力聚合", "GSPoint：修正邻域图连接",
              "PointGP：用几何关系引导邻域聚合", "MambaOut：门控卷积替换局部MLP"]:
        daily_map[(5, c)] = ("h5", c)

    daily_xml = convert_blocks(daily, daily_map, label_as_bold=True,
                               skip_sections={"产物", "本地产物"})

    ov_map = {(1, "实验总览｜截至2026年11月30日已回传信息"): None,
              (2, "轻量实验"): ("h3", "2.1 轻量实验"),
              (2, "全量实验"): ("h3", "2.2 全量实验"),
              (2, "后续计划"): ("h3", "2.3 后续计划")}
    ov_xml = convert_blocks(OV.read_text(encoding="utf-8").splitlines(), ov_map,
                            label_as_bold=False, skip_sections=set())

    intro = ("<p>同一篇飞书按日期更新。方法与协议集中在第一部分，当前状态见第二部分实验总览；"
             "每日记录只写当天变化，只列当天实际结束的实验，历史日期保留当时信息。</p>")
    xml = intro + front_xml + "<h2>二、实验总览</h2>" + ov_xml + "<h2>三、每日记录</h2>" + daily_xml
    xml = xml.replace("见文首实验总览", "见第二部分实验总览")

    (OUT / "统一稿_v3.xml").write_text(xml, encoding="utf-8")
    a = xml.index("<h2>二、实验总览</h2>")
    b = xml.index("<h2>三、每日记录</h2>")
    c = xml.index("<h3>2026-11-28</h3>")
    for i, part in enumerate([xml[:a], xml[a:b], xml[b:c], xml[c:]], 1):
        (OUT / ("v3_0%d.xml" % i)).write_text(part, encoding="utf-8")
        print("part%d %d" % (i, len(part)))

    for t, txt in re.findall(r"<h([2-6])[^>]*>(.*?)</h\1>", xml):
        print("  " * (int(t) - 2) + t + " " + re.sub(r"<[^>]+>", "", txt))
    print("len", len(xml), "tables", xml.count("<table>"), "latex", xml.count("<latex>"))


if __name__ == "__main__":
    main()
