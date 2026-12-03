# 双曲门控＋IMP双分支＋Lorentz融合快测

独立从零训练，不改旧实验。原Lorentz替换与末阶段门控互斥，本包明确改为串联：SECNet三阶段双曲门控都执行，末阶段门控输出再接Lorentz交互，然后max+mean；另一侧保持原IMP SNN。没有静默跳过末阶段门控。与原Lorentz独立实验的接入位置不同，检验整体融合，不能单独归因。

沿用轻量3596/934、10240点、增强3、batch8/累积4有效32、seed42、AdamW lr.001/wd.0001、Cosine100、最多100轮、15轮raw无提升早停、EMA.999。SNN按事件数分16段，128网格，原融合头及16步标签平滑监督；最终时间均值logits评估。无外部预训练。

## 操作

复用已验证的CUDA版Torch、numpy、h5py环境；无新CUDA扩展。不含环境、数据、权重。只用授权空闲卡。

```bash
cd /实际解压目录/imp_hgate_lorentz_quick_20261130
PY=/实际环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际新结果目录/imp_hgate_lorentz_s42
GPU=0
$PY cpu_test.py
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
$PY benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
# 按通过且留10%显存余量的最快batch选择；以下以8为例
$PY -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json"
```

GPU五步须确认三个门控、Lorentz、SNN、融合头均有梯度。忙卡退出不杀进程；五步失败不能启动训练。batch4/8/16自动累积8/4/2。新训练只用新OUT。epoch边界续训：同命令额外加`--resume "$OUT/last.pth"`。独立复评：`$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"`。训练正常结束自动评估best/last raw/EMA并保存逐样本预测。

CPU通过不等于GPU通过，当前GPU未运行。不要拿历史不同口径最高值直接计算净增益。

## 本地验证状态

8项CPU测试通过，23个Python文件语法通过；真实10240点单条CPU前向通过，参数量13807072。小尺寸五步反传和恢复通过，完整尺寸GPU反传与四卡均未验收。全量包的CPU前向使用轻量H5中的真实单条10240点样本，仅验证形状和数值，不证明全量数据通过。
