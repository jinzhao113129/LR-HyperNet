import re

on = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_rev92.xml", encoding="utf-8").read()
loc = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\统一正文_20261130\统一稿_v3.xml", encoding="utf-8").read()
print("h:", [on.count("<h%d>" % i) for i in (2, 3, 4, 5)], "table", on.count("<table>"),
      "latex", on.count("<latex>"), "link", len(re.findall(r'<a href="', on)))
print("原方法", on.count("<b>原文方法：</b>"), "借鉴", on.count("<b>我们的借鉴：</b>"))
print("旧标签", on.count("对我们的启示"), on.count("方法。</b>"))


def nums(s):
    return set(re.findall(r"\d{1,3}\.\d{2,3}", s))


print("独有差", sorted(nums(on) - nums(loc)), sorted(nums(loc) - nums(on)))
print("65.4", on.count("65.4%"), "附录", "附录" in on, "产物", "产物" in on)

days = re.split(r"(<h3>2026-\d{2}-\d{2}</h3>)", on)
for i in range(1, len(days), 2):
    seg = days[i + 1]
    h4 = re.findall(r"<h4>(.*?)</h4>", seg)
    print(re.sub(r"<[^>]+>", "", days[i]), len(h4), h4)
