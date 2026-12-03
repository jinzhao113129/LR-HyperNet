import re

s = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_统一后_rev76.xml", encoding="utf-8").read()
links = re.findall(r'<a href="([^"]+)"', s)
print("链接数:", len(links))
for l in links:
    print(l)
print("latex:", len(re.findall(r"<latex>", s)))
print("table:", len(re.findall(r"<table>", s)))
