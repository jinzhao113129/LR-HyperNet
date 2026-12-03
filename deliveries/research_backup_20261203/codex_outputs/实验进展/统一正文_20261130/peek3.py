import re

s = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_rev93.xml", encoding="utf-8").read()
c = lambda x: re.sub(r"<[^>]+>", "", x)
i = s.index("<h3>2026-11-30</h3>")
seg = s[i:]
h = re.findall(r"<h([2-6])>(.*?)</h\1>", seg)
print([(t, c(x)) for t, x in h])
print("表数", seg.count("<table>"), "提点出现", c(seg).count("近期提点汇总"))
print("行数", len(re.findall(r"<tr>", seg)))
print(c(seg)[c(seg).index("结论与下一步"):][:1500])
