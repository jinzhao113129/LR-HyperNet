# 单路SECNet：末阶段局部Derf替换

2026年11月29日。独立准备包，不添加SNN分支，不改变正在运行的两项实验。

## 改什么

只将最后阶段local MLP内部两个BN及其后的bn_local共三个BN替换为Derf：gamma*erf(alpha*x+shift)+beta。alpha=.5/shift=0/gamma=1/beta=0，均可学习。其他BN及两段FFT保留。论文主要替换LayerNorm，本实验是BN到Derf的迁移，不声称已证明BN统计是问题来源。

同一份基础SECNet先完整构造，再在独立CPU RNG上下文安装组件；共享参数初值和主随机流保留。选点/FPS/邻居预算、其余阶段、普通全局门控、max+mean读出和分类头保持。不开双曲门控、G16、CSA、PDSA或其他新组件。三项分开测，不叠加。不加载预训练或历史权重。

## 固定协议

百度单窗train3596/test934，10240点，原增强3后14384训练条目；seed42，AdamW lr.001/wd.0001，Cosine100，100轮上限、15轮raw无提升早停，EMA.999，FP32。默认batch8/累积4，有效batch32。环境沿用Python3.10+、CUDA Torch2.2+、NumPy、h5py，无新CUDA扩展。包不含数据、权重或环境。

新包只完成本地CPU验收。GPU10240点完整反传、显存及速度须在运行端验证，不能写成已通过。先测batch4/8/16并保留10%显存余量，正式训练前冻结批量。不因避免空转而自动启动。历史58.565等协议不同，不能直接相减认定组件收益；现有SDNA双分支也不是本项匹配对照。不自动新增基础组。

## 按顺序运行

以下绝对路径全部替换为实际路径，GPU只能用获准卡。三个目录都独立，不能拿别项smoke或checkpoint使用。

```bash
cd /实际解压目录/secnet_derf_quick_20261129
PY=/实际环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际新结果目录/derf_s42
GPU=0
$PY verify_cpu.py
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
$PY benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
```

确定batch8通过后，使用已生成的同配置冒烟记录训练：

```bash
mkdir -p "$(dirname "$OUT")"
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 \
  --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" \
  > "$OUT.console.log" 2>&1 &
```

也可`bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8`，依次校验/冒烟/训练/最终评估；此命令会开始训练，本地未执行。若batch4，累积自动8；batch16，累积自动2。训练中途不要换batch。指定GPU忙则退出，不杀进程、不自动换卡；外部CUDA_VISIBLE_DEVICES须指向同一张卡。

## 恢复与评估

只从本次输出的last恢复，模型、优化器、调度器、RNG、EMA及早停计数一并恢复；代码、数据、GPU和batch身份必须一致。

```bash
$PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" \
  --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```

保存best/last；结束后固定seed42评估best/last×raw/EMA，934条不丢尾batch，导出逐样本预测。回收manifest、metrics、evaluation、四份预测、权重、冒烟/测速和console日志。训练期间最高与固定种子复评分开，不仅报最高一次。

## 来源和核查

原论文、固定commit、作者源码及适配差异见references.json、reference/和研究说明.txt。source_manifest.json冻结运行源码、配置、数据预期SHA及参考文件；修改后必须重新生成清单、重新验收，不得仅改job伪装其他实验。源码中的旧IMP/Muon工具仅为继承回归测试保留，正式CLI只接受本目录单路任务，不会构造SNN。

## 本地验收结果

38项CPU测试通过，0失败；其中18项为本轮组件测试，20项为继承回归，三个包重复执行同一套测试，不能相加为114项独立测试。真实轻量H5的SHA/形状/值域及源码校验通过；26份Python源码语法通过。读取真实测试H5单条10240点数据，正式尺寸网络CPU eval前向输出有限。完整尺寸反传、GPU显存/吞吐和准确率均未验证。

完整模型1,925,855参数，基础网络1,925,849，变化+6。CPU检查日志见cpu_test.log，真实数据检查见runs/local_check_20261129/。诊断日志包括差分lambda/负权重比例、Derf缩放/平移/饱和比例或ASB阈值/掩码比例/额外谱权重；训练与验证诊断分别标注为最后一个batch，不冒充整轮均值。
