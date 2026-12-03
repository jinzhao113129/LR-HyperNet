import re

on = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_统一后_rev76.xml", encoding="utf-8").read()
on_text = re.sub(r"<[^>]+>", "\n", on)
on_text = re.sub(r"\s+", "", on_text)

dr = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展_每日更新.md", encoding="utf-8").read()
dr_lines = [re.sub(r"\s+", "", l) for l in dr.splitlines()]

missing = []
for l in dr_lines:
    l = re.sub(r"^#+", "", l).strip()
    l = re.sub(r"^[-*]\s*", "", l)
    l = l.replace("**", "")
    if len(l) < 12:
        continue
    key = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", l)
    if key not in on_text:
        missing.append(key[:70])

print("本地有、线上找不到的段落数:", len(missing))
for m in missing:
    print("MISS:", m)
