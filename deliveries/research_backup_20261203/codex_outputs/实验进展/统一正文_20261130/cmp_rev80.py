import re, collections

online = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\同步前_rev80.xml", encoding="utf-8").read()
local = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展_每日更新.md", encoding="utf-8").read()

def nums(s):
    s = s.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    return set(re.findall(r"\d{1,3}\.\d{1,3}", s))

on = nums(online)
lo = nums(local)
print("线上独有:", sorted(on - lo))
print("本地独有:", sorted(lo - on))

# round tokens
def rounds(s):
    return set(re.findall(r"第?\s?(\d{1,3})\s?轮", s))
print("轮次线上独有:", sorted(rounds(online) - rounds(local), key=int))
print("轮次本地独有:", sorted(rounds(local) - rounds(online), key=int))

# headings online
for m in re.finditer(r"<h([12345])[^>]*>(.*?)</h\1>", online):
    txt = re.sub(r"<[^>]+>", "", m.group(2))
    print(m.group(1), txt)
