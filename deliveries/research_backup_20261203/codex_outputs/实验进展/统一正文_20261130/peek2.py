import re

s = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_rev92.xml", encoding="utf-8").read()
c = lambda x: re.sub(r"<[^>]+>", "", x)
print(c(s[:s.index("<h3>1.1")])[:900])
print("=====11-30=====")
i = s.index("<h3>2026-11-30</h3>")
seg = s[i:]
print(c(seg)[:2600])
