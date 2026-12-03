import re

s = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_统一后_rev76.xml", encoding="utf-8").read()
tables = re.findall(r"<table>.*?</table>", s, re.S)
print("表格数:", len(tables))
for i, t in enumerate(tables, 1):
    rows = re.findall(r"<tr>", t)
    first = re.findall(r"<td[^>]*><p[^>]*>(.*?)</p>", t)
    print(i, "行数(含表头):", len(rows), "首格:", (first[0] if first else "")[:20])
