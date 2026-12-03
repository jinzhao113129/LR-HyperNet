# PEConv启发的局部差分聚合替换

独立准备包，未启动GPU或训练。不是PointMamba++或原PEConv完整复现。

## 改动
原流程：原24点特征邻域→SFA→注意力汇总→TFA。
本包：相同24点特征邻域→邻居原始特征减FPS中心特征→邻居维max→两层MLP→TFA。
原SFA、SFA权重和组内注意力模块从模型移除，不是旁路相加。MLP输出保持下一阶段所需通道。TFA、原门控、末端max+mean和分类头保留；不加其他组件。

## 与原文及原骨干的区别
原PEConv按空间KNN，本版复用现有特征KNN，不把t当第三个空间维。MLP采用Linear(C,D)→GELU→Linear(D,D)，是本轮冻结的适配选择。
替换输入是原始邻居/中心特征，不再使用旧组内归一化及坐标/中心拼接表示；因此是整个局部提取＋汇总的替换，不是只换SFA。
原grouper的采样、排序和输出坐标更新仍执行。原仿射归一化参数在新输出路径可能无梯度，AdamW跳过None梯度；FPS缩放参数的有效学习路径也可能变化，必须从实际梯度记录核对，不能声称学习行为完全不变。
论文PB-T50-RS消融中，普通Mamba背景PEConv提升3.85pp，BiMamba背景0.59pp。不能当作本版预期。原文K=4和默认32表述存在差异，本版明确固定复用24邻居，不称原论文配置。

## 数据与快测设置
共用此前轻量train3596/test934、10240点H5，数据不重复打包。增强3、batch8/累积4、100轮、patience15、EMA0.999、seed42；AdamW lr0.001/wd0.0001、Cosine、eps0.2平滑。无需外部预训练。
使用已有Python3.10+、CUDA版Torch2.2+、numpy、h5py环境，不需要Mamba/CUDA新增扩展。

## 检查与启动
```bash
cd /实际解压路径/peconv_replace_quick_20261127
PY=/实际虚拟环境/bin/python
DATA=/实际轻量数据目录
OUT=/实际日志目录/peconv_replace_s42
GPU=0
$PY -m unittest discover -p 'test*.py' -v
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
mkdir -p "$(dirname "$OUT")"
nohup bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8 > "$OUT.console.log" 2>&1 &
```
脚本先校验代码/数据SHA，再做真实10240点5步GPU前反向，含AdamW和EMA。有限loss/梯度、替换块非零梯度及10%显存余量都满足后才训练。指定卡忙退出，不kill、不换卡。
显存不足时，开始训练前改batch4/累积8，换OUT重新冒烟；不在线修改进行中的训练。

## 输出和恢复
保存best.pth/last.pth、逐轮metrics、配置和源码/数据SHA。结束自动评估best/last raw/EMA，导出四份逐样本预测。
```bash
CUDA_VISIBLE_DEVICES="$GPU" $PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.smoke.json" --resume "$OUT/last.pth"
```
新训练不传resume；续训仅允许本OUT/last，源码/数据/batch/GPU身份必须一致。强退留锁需先确认无活进程再移走锁，不删除结果。
22项CPU测试通过，真实GPU的显存、耗时、恢复和准确率待验收。历史协议不匹配不能直接算净增益。本包不启动新的基础对照。

论文：https://doi.org/10.1049/cvi2.70064 ，Algorithm2和Table6。
未核实到作者官方实现，本包按公开算法自写，不使用普通PointMamba代码冒充。
