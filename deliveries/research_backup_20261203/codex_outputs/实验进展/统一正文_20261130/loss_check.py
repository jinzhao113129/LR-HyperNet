import re

old = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\同步前_rev80.xml", encoding="utf-8").read()
new = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_rev92.xml", encoding="utf-8").read()

pat = re.compile(r"\d{1,3}\.\d{1,3}")
o, n = set(pat.findall(old)), set(pat.findall(new))
print("同步前有、同步后没有:", sorted(o - n))
print("同步后有、同步前没有:", sorted(n - o))

ro = set(re.findall(r"第?\s?(\d{1,3})\s?轮", old))
rn = set(re.findall(r"第?\s?(\d{1,3})\s?轮", new))
print("轮次丢失:", sorted(ro - rn, key=int)[:40])
print("轮次新增:", sorted(rn - ro, key=int)[:40])

do = set(re.findall(r"2026-11-\d{2}|1[12]月\d{1,2}日", old))
dn = set(re.findall(r"2026-11-\d{2}|1[12]月\d{1,2}日", new))
print("日期丢失:", sorted(do - dn), "新增:", sorted(dn - do))
