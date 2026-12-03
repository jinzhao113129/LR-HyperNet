# SECNet跨阶段空间结构修正快测

PDSA启发的事件适配，不是原版复现。未启动训练，真实GPU验收待完成。

## 方法
保留FPS、24点特征KNN、原傅里叶处理和末端max+mean。新增分支在每阶段组内傅里叶处理前加入固定0.1的结构残差，不改选点。
空间描述符只用原始归一化x/y，不用时间/极性、不用FPS缩放坐标。固定四象限、半径0.25，权重max(0,1-r/0.25)，零距离及半径外点贡献零，按邻居数归一化。
前阶段描述符按原邻居索引收集。MLP输入当前四象限统计、前阶段邻居描述符及相对组均值差异，共12维。下一阶段描述符为当前统计与前阶段组均值的等权平均。每次forward从零重置，不跨样本缓存。
这是自行设计的事件递推，不包含原文完整LCSD/CDIP/CICS或关键点机制。不开token、G16、CSA、双曲门控、TORE或Muon。半径/残差/递推在看结果前冻结。

## 数据和配置
共用此前轻量数据，train3596/test934、10240点，不能用全量H5。expected_data.json记录SHA，包内不重复放数据。
100轮、patience15、batch8/累积4、增强3、EMA0.999、seed42；AdamW lr0.001/wd0.0001、Cosine、原eps0.2平滑。历史成绩协议不同不能直接当净增益，本包不新增基础对照。
使用已有Linux Python3.10+、CUDA版Torch2.2+、numpy、h5py环境，不需要OpenPoints或新增CUDA扩展。本包不包含环境轮子。

## 启动
填真实绝对路径，GPU填获准空闲物理卡：
```bash
cd /实际解压位置/pdsa_event_quick_20261127
PY=/实际虚拟环境/bin/python
DATA=/实际轻量数据目录
OUT=/实际日志目录/pdsa_event_s42
GPU=0
$PY -m unittest test_pdsa test_descriptor test_readout test_preparation -v
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
mkdir -p "$(dirname "$OUT")"
nohup bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8 > "$OUT.console.log" 2>&1 &
```
脚本先校验，再做真实10240点五步前反向，包括AdamW与EMA，要求结构残差有限非零梯度且显存余量至少10%，通过才接训练。忙卡退出，不kill、不偷换卡。
如batch8不够，在开始训练前改为4（累积8），换新OUT重新冒烟；不改变进行中的训练。

## 保存与恢复
保存best.pth/last.pth，包含模型/EMA/优化器/调度器/早停/随机状态；metrics.jsonl记录逐轮loss、准确率、时间和显存。结束后自动评估best/last raw/EMA并导出四份逐样本预测。
恢复命令：
```bash
CUDA_VISIBLE_DEVICES="$GPU" $PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.smoke.json" --resume "$OUT/last.pth"
```
仅允许本目录last，代码/数据/batch/GPU需一致。新训练不传resume。强退留锁时先确认进程已退出，再移走OUT/.running.lock，不删除结果。
CPU检查已通过；真实GPU显存、速度、准确率和GPU续训待验收。未更新飞书，未改原仓库、其他准备包或队列。

## 来源
论文：https://arxiv.org/html/2506.15160v1
官方：https://github.com/AGENT9717/PointDistribution
这里不照搬原公开代码的空列表索引、无维度squeeze和缺卦限通道错位。
