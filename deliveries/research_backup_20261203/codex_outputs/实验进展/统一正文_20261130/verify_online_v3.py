import re

on = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_rev86.xml", encoding="utf-8").read()
loc = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\统一正文_20261130\统一稿_v3.xml", encoding="utf-8").read()

clean = lambda s: re.sub(r"<[^>]+>", "", s).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
print("h2/h3/h4/h5:", [on.count("<h%d>" % i) for i in (2, 3, 4, 5)])
print("表:", on.count("<table>"), "公式:", on.count("<latex>"), "链接:", len(re.findall(r'<a href="', on)))

days = re.split(r"(<h3>2026-\d{2}-\d{2}</h3>)", on)
for i in range(1, len(days), 2):
    d = clean(days[i])
    seg = days[i + 1]
    h4 = [clean(x) for x in re.findall(r"<h4>(.*?)</h4>", seg)]
    tabs = [re.findall(r"<th[^>]*><p>(.*?)</p></th>", t) for t in re.findall(r"<table>.*?</table>", seg)]
    print(d, len(h4), h4, "表数", len(tabs), [[clean(c) for c in h] for h in tabs])

# 成绩集合比对
def nums(s):
    return set(re.findall(r"\d{1,3}\.\d{2,3}", s))
print("线上独有:", sorted(nums(on) - nums(loc)))
print("本地独有:", sorted(nums(loc) - nums(on)))
print("65.4% 出现次数:", on.count("65.4%"))
print("附录:", "附录" in on, "｜产品/产物:", "产物" in on)
