# -*- coding: utf-8 -*-
"""比对线上统一后正文与本地主稿：百分数、轮次、日期、组件名。"""
import re

on = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_统一后_rev76.xml", encoding="utf-8").read()
on = re.sub(r"<[^>]+>", " ", on)
dr = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展_每日更新.md", encoding="utf-8").read()

def cmp(name, pat):
    a, b = set(re.findall(pat, on)), set(re.findall(pat, dr))
    print(name, "线上独有:", sorted(a - b), "｜本地独有:", sorted(b - a))

cmp("百分数", r"\d+(?:\.\d+)?%")
cmp("轮次", r"第\d+轮")
cmp("日期", r"2026-1\d-\d\d")

comps = ["ECE事件坐标编码", "ACPE局部时空编码", "AttenFeed", "GSPoint", "PointGP", "MambaOut",
         "PDSA", "DeepLA-Net", "PointMamba++", "IMP-SNN", "Muon", "AGCN", "TORE", "EST", "EV-VGCNN"]
print("组件讲解三问缺失:", [c for c in comps if on.count("解决的问题") < 1])
print("‘我们的借鉴’次数:", on.count("我们的借鉴"), "‘原文方法’次数:", on.count("原文方法"))
print("论文链接数:", on.count("http"))
for k in ["68.31", "68.74", "45.29", "57.39", "55.03", "56.10", "61.88", "58.89", "77.25", "80.37"]:
    print(k, on.count(k))
