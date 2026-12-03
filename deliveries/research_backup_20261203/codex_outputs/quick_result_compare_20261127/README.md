# 快测结果的配对验收

本工具不训练、不占GPU、不读取日志最高值。输入是现有准备包导出的固定seed逐样本预测NPZ。

先核对两边manifest中的数据SHA、训练轮数/调度、batch/累积、增强、EMA及骨干版本；NPZ本身不能证明训练协议一致。
原IMP与相邻步引导应使用相同双路底座，不能混入修改后的其他组件。PEConv/辅助监督若缺少匹配基础结果，只报告候选成绩，不用历史不匹配结果制造组件收益，也不自动补跑用户取消的基础对照。

主分析raw对raw；EMA另外比较。best/last分列，不在四个结果里挑最高后宣称显著。多候选多终点为探索性，不把单个p值当最终发现。

```bash
python compare.py --reference /基准输出/best_raw.npz --candidate /候选输出/best_raw.npz --output /结果目录/paired.json
```

报告：准确率差、纠错数、伤害数、精确McNemar p、逐记录配对bootstrap95%区间（10000次，seed20261127）、输入SHA。
遇到重复mark拒绝计算：多窗口或增强结果先按原记录汇总，不能假装独立样本。样本顺序/标签/评估seed/batch不同也拒绝，不静默对齐。

CPU三项自测通过；尚无本轮真实候选预测，因此没有计算真实提点或显著性。即使单种子配对区间为正，也不能代替多个训练种子。

请回收每个已跑实验的manifest.json、metrics.jsonl、evaluation.json及四份best/last raw/EMA预测NPZ，不必重新传数据H5。GPU冒烟JSON另保留。

给豆包：该工具仅核对配对效果，不替代协议审查。请只读检查统计口径，不替用户重选最高结果，不修改旧实验，不自行写飞书。真实结果回来再将数字加入本地每日记录。
