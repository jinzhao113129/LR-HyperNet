# PointGP＋双曲门控＋IMP双分支＋Lorentz融合快测

独立从零训练，不改旧实验。原Lorentz替换与末阶段门控互斥，本包明确改为串联：SECNet三阶段双曲门控都执行，末阶段门控输出再接Lorentz交互，然后max+mean；另一侧保持原IMP SNN。没有静默跳过末阶段门控。与原Lorentz独立实验的接入位置不同，检验整体融合，不能单独归因。

沿用轻量3596/934、10240点、增强3、batch8/累积4有效32、seed42、AdamW lr.001/wd.0001、Cosine100、最多100轮、15轮raw无提升早停、EMA.999。SNN按事件数分16段，128网格，原融合头及16步标签平滑监督；最终时间均值logits评估。无外部预训练。

## 操作

复用已验证的CUDA版Torch、numpy、h5py环境；无新CUDA扩展。不含环境、数据、权重。只用授权空闲卡。

```bash
cd /实际解压目录/imp_hgate_lorentz_pointgp_quick_20261130
PY=/实际环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际新结果目录/imp_hgate_lorentz_pointgp_s42
GPU=0
$PY cpu_test.py
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
$PY benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
# 按通过且留10%显存余量的最快batch选择；以下以8为例
$PY -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json"
```

GPU五步须确认三个门控、Lorentz、SNN、融合头均有梯度。忙卡退出不杀进程；五步失败不能启动训练。batch4/8/16自动累积8/4/2。新训练只用新OUT。epoch边界续训：同命令额外加`--resume "$OUT/last.pth"`。独立复评：`$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"`。训练正常结束自动评估best/last raw/EMA并保存逐样本预测。

CPU通过不等于GPU通过，当前GPU未运行。不要拿历史不同口径最高值直接计算净增益。


## 新增PointGP的位置

最后阶段：分组→原空间傅里叶/GELU→PointGP几何引导邻域聚合→原时间傅里叶→局部MLP/BN→双曲门控→Lorentz交互→max+mean读出→与原IMP分支融合分类。其余阶段不加PointGP。仍用原单组件的归一化组坐标、dt与dx/dy独立映射、零初始化关系偏移和组均值残差，没有换成双曲PointGP。

与当前在跑的三组件融合是两个独立实验。本包必须从零训练，用新OUT，不从旧融合checkpoint续训；只在三组件基础上增加PointGP，不改变训练配方。无法与旧包混用smoke或benchmark报告。论文链接：https://www.ijcai.org/proceedings/2026/222 。当前只做准备，不启动、不覆盖在跑包。不能预先认定组合涨分。

本地验证：8项CPU测试及真实10240点CPU前向通过，确认三层门控、Lorentz、PointGP与IMP分支有梯度；GPU冒烟/测速/准确率未测。未启动训练。
