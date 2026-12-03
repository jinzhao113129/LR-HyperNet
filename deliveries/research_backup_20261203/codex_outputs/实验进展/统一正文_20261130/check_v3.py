import re, collections

xml = open(r"D:\UserData\Desktop\学习\进组\codex_outputs\实验进展\统一正文_20261130\统一稿_v3.xml", encoding="utf-8").read()

# 每天四个 h4
days = re.split(r"(<h3>2026-\d{2}-\d{2}</h3>)", xml)
for i in range(1, len(days), 2):
    d = re.sub(r"<[^>]+>", "", days[i])
    seg = days[i + 1]
    h4 = re.findall(r"<h4>(.*?)</h4>", seg)
    print(d, len(h4), h4)

# 表格表头
print("---- 表头 ----")
for t in re.findall(r"<table>.*?</table>", xml):
    heads = re.findall(r"<th[^>]*><p>(.*?)</p></th>", t)
    heads = [re.sub(r"<[^>]+>", "", h) for h in heads]
    print(len(heads), heads)

print("---- 关键词 ----")
for k in ["65.4%", "附录", "产物", "待回收"]:
    print(k, xml.count(k))
print("结果行数(待回收):", xml.count("待回收"))
for k in ["66.809", "61.670", "55.67", "52.68", "61.56", "61.99", "60.39", "61.24",
          "68.95", "68.31", "68.74", "45.29", "42.51", "43.90", "44.22", "57.39",
          "58.46", "56.64", "58.89", "55.03", "55.35", "53.75", "54.71", "58.67",
          "64.67", "63.60", "56.10", "61.88", "80.37", "77.25"]:
    c = xml.count(k)
    if c != 1:
        print("次数字段", k, c)
print("latex blocks:", xml.count("<latex>"))
