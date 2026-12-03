import re

old = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\同步前_rev80.xml", encoding="utf-8").read()
new = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_rev92.xml", encoding="utf-8").read()
clean = lambda s: re.sub(r"<[^>]+>", "", s)

for tok in ["1.0", "第8轮", "第23轮", "第41轮", "第62轮", "第79轮", "第80轮", "11月23日", "11月30日"]:
    for name, s in (("OLD", old), ("NEW", new)):
        for m in re.finditer(re.escape(tok), s):
            print(name, tok, "…" + clean(s[max(0, m.start() - 40):m.end() + 40]) + "…")
    print("-")
