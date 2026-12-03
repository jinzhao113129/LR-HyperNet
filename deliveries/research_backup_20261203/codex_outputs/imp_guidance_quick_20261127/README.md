# IMP双分支相邻时间步引导：独立后续快测

不修改进行中的IMP任务；从零训练独立实验，比较同协议IMP双分支，不加载历史最佳权重。

## 原理和适配
沿用SECNet＋IMP机制SNN双路、16段事件及融合头。每步融合logits的平滑CE保持不变，训练额外加入后一步对前一步的KL引导：温度2、系数1、保留15个相邻步损失中的最大项，其余以0.5概率丢弃，保留项归一化平均。公式L=原逐步平滑CE+Guidance。
后一步概率detach作为教师是本包明确的适配选择；原论文文本未明确其梯度处理，不宣称逐行复现。此处引导对象是双路融合logits，不是独立SNN头。
不同时加入膜电位平滑，不改初始膜电位/神经元/推理，不加其他组件。测试仍取16步logits均值。随机drop使用Torch随机流，checkpoint恢复随机状态。训练日志额外记录最后一个batch的base_ce和guidance，明确不是整轮均值。
风险：晚一步不保证更正确，尤其原本误判或跨段变化较大时；可能压制有效时间差异。不能保证在IMP已有TET-S上仍有叠加收益。

## 文献证据
Rethinking Spiking Neural Networks from an Ensemble Learning Perspective，ICLR2025，Table2。
CIFAR10-DVS单独Guidance在VGG9/ResNet18/SpikingResformer分别+2.26/+2.60/+1.63pp；不是本项目预计提点。该论文最高N-Caltech结果含知识迁移，不能当从零训练参考。
https://arxiv.org/html/2502.14218v1

## 配置
轻量train3596/test934、10240点，共用已发H5；增强3、batch8/累积4、100轮、patience15、EMA0.999、seed42；AdamW lr0.001/wd0.0001、Cosine、eps0.2。
环境复用Python3.10+、CUDA版Torch2.2+、numpy、h5py；包不含数据/权重/环境。不增加预训练或教师网络。

## 检查与启动
```bash
cd /实际解压路径/imp_guidance_quick_20261127
PY=/实际虚拟环境/bin/python
DATA=/实际轻量数据目录
OUT=/实际日志目录/imp_guidance_s42
GPU=0
$PY -m unittest discover -p 'test*.py' -v
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
mkdir -p "$(dirname "$OUT")"
nohup bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8 > "$OUT.console.log" 2>&1 &
```
先校验代码和数据，再做真实10240点五步GPU冒烟（含实际优化器与EMA），检查两路梯度/有限值/10%显存余量，通过后自动训练和评估；忙卡退出，不kill不换卡。
若原IMP用batch4，本实验必须同样batch4/累积8，启动命令最后参数改4；不能只因本包能用batch8就直接与batch4结果算增益。

## 保存恢复
保存best/last与EMA、优化器、调度器、早停、随机状态。结束导出best/last raw/EMA四份预测。固定evalseed42，原始最高日志与最终复评分别报告。
```bash
CUDA_VISIBLE_DEVICES="$GPU" $PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.smoke.json" --resume "$OUT/last.pth"
```
新训练不传resume，仅从本OUT/last续训，代码/数据/batch/GPU身份一致；强退留锁先核对进程已退出后再处理锁。
本地CPU测试通过；真实GPU、耗时、显存、准确率待验收。只准备不启动，不改原实验、不更新飞书。
