# PointNorm双向特征归一化独立快测

问题：保留SECNet两段傅里叶，在最后阶段分组后的学习特征只替换这一项，是否能改善轻量分类？
论文：https://arxiv.org/abs/2207.06324
边界：PointNorm，IJCNN 2023 Oral；不是2025/2026新论文。只迁移LMGS双向归一化。
详细公式、原文方法、历史去重和风险见problem_eval.txt。三个新包彼此不叠加，不加SNN、门控、Lorentz、G16或CSA，不加载预训练。

## 环境与数据
复用Linux Python3.10+、CUDA Torch2.2+、NumPy、h5py，无新CUDA扩展、geoopt或网络下载。
数据只用现有train3596/test934、10240×4的轻量H5，SHA见expected_data.json。不是全量、CIFAR或TORE缓存；压缩包不含数据、权重和环境。
seed42；增强3后14384训练条目；AdamW lr0.001/wd0.0001；Cosine100；上限100轮；Raw连续15轮无提升早停；EMA0.999；FP32；有效batch32。
默认batch8/累积4，batch4/累积8或batch16/累积2需测速后冻结，中途不改。只用获准的空闲GPU，不杀进程、不改其他实验。

## 检查与测速
将下面路径换成实际绝对路径，OUT必须是新目录。
```bash
cd /实际解压目录/secnet_dualnorm_quick_20261203
PY=/实际环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际结果目录/dualnorm_s42
GPU=0
"$PY" verify_cpu.py
"$PY" run.py check --data "$DATA" --output "$OUT" --batch 8
"$PY" benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
```
依次测速4/8/16，每次为真实10240点五步前反向。检查新增参数非零梯度、有限值、吞吐和至少10%显存余量。全失败不训练。指定卡忙则退出，CUDA_VISIBLE_DEVICES如已设置须与GPU一致。

## 启动与恢复
以batch8通过为例：
```bash
mkdir -p "$(dirname "$OUT")"
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" > "$OUT.console.log" 2>&1 &
```
训练结束自动评估best/last×Raw/EMA，输出934条逐样本预测与evaluation.json，不丢尾batch。
恢复只能用同一OUT的last.pth，不能加载旧实验或另一个包的权重：
```bash
"$PY" run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
"$PY" run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```
支持模型、优化器、调度器、EMA、早停计数及RNG恢复，按epoch边界恢复；不是中断batch精确重放。已达到早停或100轮的checkpoint只补评，不额外训练。
回收metrics.jsonl、manifest.json、evaluation.json、四份预测、best/last权重、CPU和GPU验收日志。

## 当前验收
CPU测试和完整尺寸CPU前向以本包验证报告为准。GPU五步、显存、吞吐和准确率尚未实测，不能把CPU通过写成GPU通过。继承IMP/Muon/Token文件仅供回归，正式CLI只允许本包冻结任务。历史分数、双分支结果不自动作为匹配单组件基线。
