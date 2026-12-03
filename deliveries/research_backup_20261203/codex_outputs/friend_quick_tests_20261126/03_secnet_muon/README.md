# SECNet只换Muon优化器：朋友机器运行说明

保留原max+mean与原分类头，只将适用隐藏矩阵的更新改为Muon。

## 1. 数据与环境

使用**我们的轻量单窗数据**：train3596/test934、每条10240×4，顺序t/x/y/p，极性-1/+1。
朋友之前的全量62703/5226不能用于这次快测。三个包共用同一份轻量train.h5和test.h5。
不要重新下载/划分/生成这份H5。`expected_data.json`记录本地实算SHA，运行入口会强制核对。
本包不含数据、权重或虚拟环境，也不使用外部预训练。

沿用已有可运行的Linux PyTorch环境，Python3.10+、PyTorch2.2+、NumPy、h5py即可。
CUDA版Torch必须匹配朋友机器驱动，不能把本地Windows/CPU环境照搬。现有全量环境若满足版本可复用。
离线缺包时先在匹配的Linux联网环境准备wheel，再`pip install --no-index --find-links=/路径/wheels 包名`；
本包不包含CUDA轮子，未把离线安装写成已验证。

```bash
cd /实际解压目录/03_secnet_muon
PY=/实际虚拟环境/bin/python
DATA=/实际轻量数据目录
OUT=/实际日志目录/03_secnet_muon_s42
GPU=2
$PY -c 'import torch,numpy,h5py; print(torch.__version__,torch.version.cuda,torch.cuda.is_available())'
$PY -m unittest test_preparation test_readout -v
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
```

预期：20项CPU测试通过，check输出3596/934与数据SHA。报SHA不符先核对文件，不绕过检查。
不需要安装旧trainer用的tensorboard/sklearn；实际入口是本包run.py。

## 2. 冻结的快测设置

- 100轮上限、连续15轮raw验证准确率不升即停，seed42。
- batch8/累积4，有效batch32，FP32；增强3使训练条目变14384，测试不增强。
- 每次参数更新后维护EMA0.999；raw准确率选best，另保存last；最终四份预测分别导出。
- AdamW组lr0.001/wd0.0001、Cosine；标签平滑eps0.2。
- 每个实验独占一张指定卡；不是DDP，也不占其他卡。不改任何正在跑的任务。

Muon学习率0.02、动量0.95、Newton–Schulz五步；辅助AdamW学习率0.001、
betas=(0.9,0.999)、eps=1e-8；两组weight decay均0.0001，随100轮Cosine同步衰减。
隐藏Linear/Conv权重用Muon；输入嵌入、最后分类层、FFT参数、偏置和归一化参数用AdamW。
Conv1d展平为[out,in×kernel]再更新；grad=None直接跳过，分组写入manifest。
不加token、CSA、G16或双曲门控。0.02是本轮预先固定的候选学习率，尚未证明适合SECNet。
历史基线若调度/批量不同，仅作参考，不能把差值直接认定为优化器净收益；本轮不另训基础对照。

## 3. 一条命令：检查→冒烟→训练→评估

```bash
mkdir -p "$(dirname "$OUT")"
nohup bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8 > "$OUT.console.log" 2>&1 &
echo $!
tail -n 30 "$OUT.console.log"
```

start.sh先做数据/代码检查，再跑真实10240点batch8五步GPU前反向。
只有loss/梯度有限、分支有梯度、峰值预留≥10%显存后才自动接训练；失败即退出，不会硬接。
显存不足时保留失败日志；三包尚未正式训练的话，三包统一换成最后参数`4`（累积8），换新OUT再运行。
不要一组batch4、一组batch8后直接算组件增益；已经启动的实验不在中途改batch。
指定卡忙会退出；不会kill已有作业，也不会偷偷换卡。请先用`nvidia-smi`核对物理卡号。
一张卡只起一个包，GPU编号由上面的GPU变量决定，不必固定GPU0。

## 4. 查看进度与结果

`$OUT/metrics.jsonl`每轮写train/test准确率、loss、学习率、耗时、显存和早停计数。
`$OUT/last.pth`与`best.pth`每轮原子保存；`$OUT/manifest.json`记录配置、代码/数据SHA、GPU UUID。
训练结束自动生成`evaluation.json`和best/last各自raw/EMA的四份NPZ（标签、mark、预测、logits）。
固定评估seed42、同训练batch；FPS随机性会使最终固定种子评估和训练中最高值有所不同，分开报告。
吞吐与总时长先看本卡smoke和前三轮实际结果，不预先保证速度或收益。

## 5. 中断恢复

确认旧进程已退出，保留同一个OUT，使用已通过的同配置冒烟记录：
```bash
CUDA_VISIBLE_DEVICES="$GPU" $PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 \
  --output "$OUT" --smoke "$OUT.smoke.json" --resume "$OUT/last.pth"
```
新训练不传resume；已有OUT会被拒绝。恢复模型、EMA、优化器、调度器、轮数、早停和随机状态；
只从本目录last续训，代码/数据/batch/GPU身份改变会报错。恢复单元测试已过，真实GPU恢复待验收。
若机器被强制关机留下`.running.lock`，先确认该OUT没有活进程，再手动移走这一把锁，不删除结果目录。
独立重评：把上面命令中的`train`换成`evaluate`，去掉`--smoke/--resume`参数。

## 6. 回传什么

回传`OUT.console.log`、`OUT.smoke.json`、manifest、metrics、evaluation和四份预测NPZ；保留best/last权重。
先发前三轮记录确认配置即可，不需要等100轮才发现问题。
本地已经通过CPU检查；**真实10240点GPU冒烟、显存、速度、准确率尚未实测**，不能写成已通过。
三个实验各自判断；不自动融合TORE，不重开选点，不自动启动别的实验。

## 7. 来源与复现边界

骨干来自既有`global_readout_quick_20261126/bundle/models`独立快照，原仓库与在跑实验未修改。
快测增强函数原样复用；此包使用独立run.py，num_workers=0、尾累积窗口正确归一化、完整状态保存。
因此是沿用项目配方的新交付入口，不声称与历史训练器逐步数值完全相同。
参考源码和适配边界见`references.json`；本包SHA见source_manifest与zip同名.sha256。
