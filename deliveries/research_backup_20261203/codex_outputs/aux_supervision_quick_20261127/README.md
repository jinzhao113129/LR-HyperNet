# SECNet中间层辅助监督快测

受DeepLA-Net深监督思路启发的简化分类适配，不是完整HDS复现。未启动训练，GPU待验收。

## 方法与边界
前两个阶段分别对中心特征取平均，接Linear分类头预测整条样本101类。训练目标：L=最终平滑CE+0.05*第一头平滑CE+0.05*第二头平滑CE。两头总权重固定0.1，不依据测试表现调权重。
只训练时运行辅助头；eval不执行辅助池化和分类，仍只使用原最终分类头。checkpoint保留辅助头便于严格恢复，不必物理删除。
这不是给每个事件点标类别，不使用额外教师、预训练、蒸馏或原文空间相关损失。不加PDSA、token、G16、CSA、门控、TORE或Muon。
中间监督可能过早约束浅层特征，不能保证涨分；首版只检验这一因素。

## 协议
百度单窗train3596/test934、10240点，共用此前轻量H5，包内不重复放数据。增强3使训练条目14384。100轮上限、patience15、batch8/累积4、EMA0.999、seed42；AdamW lr0.001/wd0.0001、Cosine、项目eps0.2平滑。
Python3.10+、CUDA版Torch2.2+、numpy、h5py；复用已有环境，不需新增CUDA扩展。当前只有CPU验收，不承诺实际显存或速度。

## 检查与运行
```bash
cd /实际解压位置/aux_supervision_quick_20261127
PY=/实际虚拟环境/bin/python
DATA=/实际轻量数据目录
OUT=/实际日志目录/aux_supervision_s42
GPU=0
$PY -m unittest discover -p 'test*.py' -v
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
mkdir -p "$(dirname "$OUT")"
nohup bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8 > "$OUT.console.log" 2>&1 &
```
先检查源码和数据SHA，再做真实10240点五步冒烟，要求有限loss/梯度、辅助头有非零梯度、显存余量至少10%，通过才自动训练。忙卡退出，不kill、不擅自换卡。显存不够在训练开始前换batch4/累积8、新OUT重新冒烟。

## 输出与恢复
best.pth/last.pth保存模型、EMA、优化器、调度器、早停和随机状态。metrics.jsonl逐轮记录，结束自动导出best/last raw/EMA四份固定seed42预测及evaluation.json。日志最高与固定种子复评分开报告，历史不匹配协议不能直接算组件净收益。
```bash
CUDA_VISIBLE_DEVICES="$GPU" $PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.smoke.json" --resume "$OUT/last.pth"
```
新训练不传resume。仅从本目录last恢复，代码/数据/batch/GPU身份需一致。强退留锁，确认进程退出后才移走OUT/.running.lock，不删除结果。
没有新增基础对照，没有改原仓库、PDSA或已有三包，不更新飞书。

## 参考
DeepLA-Net，CVPR2025。这里借鉴训练监督思想，不照搬分割标签或完整混合深监督。
作者仓库：https://github.com/zeng-ziyin/DeepLA-Net
公开训练入口：https://github.com/zeng-ziyin/DeepLA-Net/blob/main/S3DIS/train.py
