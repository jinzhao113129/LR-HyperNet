import re

on = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_rev93.xml", encoding="utf-8").read()
md = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\近期提点汇总_汇报摘录_20261130.md", encoding="utf-8").read()
c = lambda x: re.sub(r"<[^>]+>", "", x).strip()

tbl = on[on.index("近期提点汇总"):]
tbl = re.search(r"<table>.*?</table>", tbl, re.S).group(0)
rows = [[c(x) for x in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
        for tr in re.findall(r"<tr>.*?</tr>", tbl, re.S)]
local = []
for line in md.splitlines():
    if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
        local.append([x.strip() for x in line.strip().strip("|").split("|")])
print("线上行", len(rows), "本行", len(local))
for a, b in zip(rows, local):
    if a != b:
        print("DIFF", a, "\n     ", b)
print("一致" if rows == local else "不一致")

# 段落一致性
for para in ["SDNA＋双曲门控另有训练最好64.67%", "汇报重点：已有较强正向记录"]:
    print(para[:12], "线上有", para in c(on), "本地有", para in md)
