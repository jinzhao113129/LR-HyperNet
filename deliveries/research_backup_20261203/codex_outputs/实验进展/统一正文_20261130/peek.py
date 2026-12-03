import re

s = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\备份\线上_统一后_rev76.xml", encoding="utf-8").read()
i = s.find("二、实验总览")
print(s[i - 30:i + 700])
print("=========")
j = s.find("1.8.1 单窗实验对比")
print(s[j - 20:j + 700])
