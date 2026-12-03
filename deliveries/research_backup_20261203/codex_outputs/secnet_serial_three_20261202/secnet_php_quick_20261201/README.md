# PHP极谐波全局读出

独立单路SECNet快测，不叠加已有组件，不加SNN。方法、来源、适配差异与验收标准见problem_eval.txt；代码commit及SHA见references.json。PointCRA为2026预印本，PHP为BMVC2025，FDConv为CVPR2025。全部使用现有H5，不重建样本。

## 方法说明

**解决的问题：** max/mean只保留极值或均值，可能遗漏整个特征分布的形状。

**原文方法：** PHP逐通道沿点维排序，再用极谐波变换汇总特征矩阵。来源：[BMVC2025](https://bmvc2025.bmva.org/proceedings/381/)。原文PointNet++的ModelNet40结果90.6→90.9，并不保证迁移后大幅提升。

**我们的借鉴：** 替换尾部max+mean，不换骨干。固定p/q各16个mode，256复系数保留实部和虚部共512维，分类器首层改为512输入，其余保持。原文未明确实数化实现，本包的实虚拼接是显式适配，不称原分类头复现。排序只发生在读出内部，不重新排骨干点序；极坐标来自排序矩阵索引，不是物理事件角度。逐通道排序不保留原点的跨通道对应，不将它称为真实物体几何重建。模式分块计算但不删频，运行端必须测额外开销。

## 数据与训练

只用现有N-Caltech101百度单窗train3596/test934、10240×4，极性±1；增强3后14384训练条目，两段FFT不改。seed42，AdamW lr.001/wd.0001，Cosine100，100轮上限、15轮raw无提升早停，EMA.999，FP32。默认batch8/累积4，有效batch32；不加载旧权重或外部预训练。不启用SNN、双曲门控、G16、CSA或第一批三组件。

复用Linux Python3.10+、CUDA版Torch2.2+、NumPy、h5py。无新CUDA扩展、无网络依赖。包不含H5、权重或环境。现有数据SHA在expected_data.json冻结。不要用CIFAR、全量或TORE派生数据。

## 依次检查与测速

所有路径替换成实际绝对路径；GPU只能用获准的空闲卡，不改当前作业。

```bash
cd /实际解压目录/secnet_php_quick_20261201
PY=/实际环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际新结果目录/php_s42
GPU=0
$PY verify_cpu.py
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
$PY benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
```

测速依次测batch4/8/16的真实10240点五步前反向，核对新模块梯度、有限值、显存和吞吐；保留10%显存余量。失败不启动训练。指定GPU忙则退出，不kill或自动换卡；外部CUDA_VISIBLE_DEVICES须指向同一张卡。

## 冻结batch后训练

例如batch8通过：

```bash
mkdir -p "$(dirname "$OUT")"
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 \
  --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" \
  > "$OUT.console.log" 2>&1 &
```

也可`bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8`串联检查/冒烟/训练/最终评估；该命令会训练，本地未运行。batch4自动累积8、batch16累积2；正式训练前选定，中途不改。三个包各用新结果目录，不能共享smoke或checkpoint。

## 恢复与最终评估

```bash
$PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" \
  --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```

只从本目录last恢复；严格核对代码/数据/GPU/batch身份，恢复模型、优化器、调度、EMA、早停和RNG。保存best/last，最终固定seed42评估raw/EMA四种组合，934条不丢尾batch，导出逐样本logits/预测/标签/mark。回收metrics、manifest、evaluation、四份预测、权重和冒烟/测速/console日志。

机制诊断只读取最近batch的中心缺席比例、Pn、谐波系数RMS或固定频段配置，不额外前向。历史58.565等分数及当前双分支都不是自动匹配对照，不自行重跑用户取消的基础组。单种子只作筛选，若有效再补多种子。

## 验收边界

GPU完整10240点反传/显存/速度及训练准确率需要运行端实测，CPU通过不能写成GPU通过。源码SHA涵盖运行、配置、数据预期和参考文件；修改代码后需重新生成清单并验收。旧IMP/Muon工具仅用于继承回归，正式CLI只接受本包单路任务。



## 已完成与待完成检查

37项CPU测试通过（17项本批测试＋20项继承回归，三个包重复同一套测试，不是111项独立测试）；27个Python文件语法通过。轻量H5 SHA及3596/934条目通过。真实单条10240点CPU前向有限，输出[1,101]，参数量1780441，基线1925849。小输入5步反传、关闭路径、严格重载、完整优化器/调度/EMA/RNG续接已通过。GPU完整尺寸反传、显存、吞吐及准确率尚未验证。
