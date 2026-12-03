# -*- coding: utf-8 -*-
"""生成 12-02 日报与总览补丁。复用线上表格行，避免手抄错值。"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_doc import convert_blocks, table_html  # noqa: E402

OUT = Path(__file__).parent
ONLINE = OUT / "online_rev110b.xml"
SRC = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\2026-12-02.md")


def rows_of(table_xml):
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", table_xml, re.S):
        cells = [re.sub(r"<[^>]+>", "", c).strip()
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)]
        rows.append(cells)
    return rows


s = ONLINE.read_text(encoding="utf-8")
tables = re.findall(r"<table>.*?</table>", s, re.S)
t21 = [t for t in tables if "结束日期／状态" in t and "best EMA" in t][0]
r21 = rows_of(t21)
new21 = ["PointCRA／PHP／FDConv（各独立）", "已准备，启动待回传",
         "100轮上限／15轮早停", "—", "—", "—", "—", "—"]
assert r21[-1][0].startswith("差分聚合"), r21[-1]
r21.insert(len(r21) - 1, new21)
(OUT / "t21_new.xml").write_text(table_html(r21), encoding="utf-8")
print("t21 rows", len(r21), "cols", {len(r) for r in r21})

t22 = [t for t in tables if "评价单位" in t][0]
r22 = rows_of(t22)
r22.append(["原IMP-SNN双分支三卡全量", "训练中，9/150轮，第10轮1600/5225",
            "单窗（窗口级，训练期间）", "78.59"])
(OUT / "t22_new.xml").write_text(table_html(r22), encoding="utf-8")
print("t22 rows", len(r22), "cols", {len(r) for r in r22})

P22 = ("<p>非完成150轮后的结果，不称为官方82.4%的精确复现。全量与轻量、窗口与记录分别报告。"
       "原IMP双分支三卡全量为每卡batch4／累积3、有效batch36，采用SyncBN，无EMA、早停与额外在线增强；"
       "快测另用一张卡，两项不共享GPU。第9轮窗口级78.59%是训练期间验证结果，不与三窗记录级80.37%直接比较。</p>")
(OUT / "p22_new.xml").write_text(P22, encoding="utf-8")

P23 = ("<p>优先回收已跑实验的最终评估。原IMP双分支三卡全量已完成9/150轮、第10轮进行中，"
       "第9轮窗口级78.59%为当前最好，按既定150轮协议继续，不中途改学习率、增强或批量。"
       "IMP＋双曲门控＋Lorentz融合快测最后回传仍为第17轮、训练期间最好67.45%，本轮没有新回传。"
       "PointCRA、PHP、FDConv三项只完成CPU测试与轻量校验，先做GPU五步验证与batch4/8/16测速，"
       "预留10%显存后再冻结配置训练，GPU结果未回收前不写成已启动。"
       "ECE、ACPE、AttenFeed暂不进入融合；不重启已跑过的相同组合。"
       "结束日期仍待核对的项，拿到原始日志时间后再按日归档，成绩不在此过程中删改。</p>")
(OUT / "p23_new.xml").write_text(P23, encoding="utf-8")

md = SRC.read_text(encoding="utf-8").splitlines()
body = [l for l in md if not l.startswith("# 实验进展｜")]
m = {}
for k in ("当日进展", "实验结果与状态", "方法与论文", "结论与下一步"):
    m[(2, k)] = ("h4", k)
m[(3, "原IMP双分支全量")] = ("pb", "原IMP双分支全量")
m[(3, "三项新增单路快测")] = ("pb", "三项新增单路快测")
for k in ("PointCRA：根据特征变化校准邻域权重",
          "PHP：用极谐波描述整体特征分布",
          "FDConv：让通道变换随输入调整"):
    m[(3, k)] = ("h5", k)
xml = "<h3>2026-12-02</h3>" + convert_blocks(body, m, label_as_bold=True, skip_sections=set())
(OUT / "day1202.xml").write_text(xml, encoding="utf-8")
print("day len", len(xml), "tables", xml.count("<table>"), "latex", xml.count("<latex>"))
print("h5", xml.count("<h5>"), "bold labels", xml.count("<b>解决的问题：</b>"),
      xml.count("<b>原文方法：</b>"), xml.count("<b>我们的借鉴：</b>"))
print("links", xml.count("<a href="))
