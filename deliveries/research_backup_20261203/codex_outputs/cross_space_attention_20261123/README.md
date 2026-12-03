# 跨空间注意力：独立组件准备

## 实验目的
在现有 SECNet 上单独加入跨空间注意力，检验其对单窗分类的影响。本实验不启用双曲距离门控、G16 或 cosine_near，也不改当前运行中的融合实验。

参考本地 ECAF-GCN 论文第5–6页的跨空间注意力：双曲结构表示提供 Q，欧式特征提供 K/V。原论文研究事件目标检测；本包是面向 SECNet 分类的改造，不是论文完整复现，也不预设一定涨分。

## 模块位置与计算
只在最后一个 stage（索引2）中，时间傅里叶编码和 GELU 之后、原有局部/全局融合之前加入一次模块。默认输入为540通道、512个中心，不对10240个原始点直接做全局注意力。

特征先投影到64维，构建16邻居的特征图。在双曲分支中，经原点指数映射进入 Poincare 球，用双曲距离构建邻接权重，在切空间加权聚合，再产生结构查询 Q。欧式投影提供 K/V，使用4头注意力，将输出投影回原通道并残差相加；残差系数初始0.1，可学习。曲率参与邻接距离计算，因此不是仅做一次 exp/log 往返。

这里的图由特征构建，线性变换也不是原文完整的 Mobius GCN；不能把模块输出直接解释成已经学到对象层级。原有 SECNet 通道融合保留，新增双曲距离门控保持关闭。

## 对照与配置
- hyperbolic：本次独立组件，默认选项。
- euclidean：相同模块结构，将结构图距离改成欧式；曲率参数不训练，用来区分注意力增益与双曲几何增益。
- baseline：同一冻结代码关闭新增模块，仅在需要匹配对照时运行。

快测数据 train3596/test934，每条10240点；batch4、累积8、有效batch32，AdamW，学习率0.001，权重衰减0.0001，增强3，EMA0.999，seed42，最多300轮，早停20轮。训练中的常规验证是 raw 口径；EMA须另行评估。历史66.06和63.597不能直接替代本次匹配对照，尤其训练batch和评估种子存在差异。

## 使用方法（当前只准备，未启动）
以下命令在解压目录执行，DATA和OUT替换为服务器绝对路径；每个实验使用新OUT。启动器仅使用GPU0，并检查占用，不会自动杀进程。

```bash
# 仅检查代码并打印命令，不训练
python run_quick.py --data-path /absolute/path/data --output-root /absolute/path/new_output
# 加读数据形状检查，仍不训练
python run_quick.py --data-path /absolute/path/data --output-root /absolute/path/new_output --check-data
# 后续审查及真实10240点显存检查通过后，才执行这一条
python run_quick.py --data-path /absolute/path/data --output-root /absolute/path/new_output --variant hyperbolic --execute
```

欧式对照使用 --variant euclidean，配独立输出目录。启动器不自动排队跑三组。不要在当前融合实验占用GPU时另起本组件。

严格恢复与评估入口：
```bash
python evaluate.py --checkpoint /absolute/path/best_checkpoint.pth --data /absolute/path/data --output /absolute/path/raw_predictions.npz --weights raw --seed 42 --batch 4
```
需要本包训练器保存的args和完整权重。缺失组件权重会报错，不静默忽略。EMA改为 --weights ema，分别保存结果。

## 已完成验证与待验收
CPU上使用 D:/Pyhton/python.exe，6项单测通过：组件前后向及曲率梯度、改变曲率确实影响结构查询、零输入和小图边界、真实SECNet小点数前后向及单独接入、关闭组件时与原快照逐元素一致、参数解析与checkpoint严格恢复。

真实骨干测试使用128点小输入，不代表10240点训练已经验证。GPU吞吐、峰值显存、完整训练准确率均待验收；未部署服务器，未启动训练，未提交Git。

## 文件说明
- bundle/models/cross_space_attention.py：新增组件。
- bundle/models/FECNet.py：最后stage接入开关。
- bundle/tools/train_frequency_ncaltech.py：参数传递及续训配置校验。
- bundle/tools/extract_preds.py：按保存参数重建组件。
- launch_common.py、run_quick.py：固定配置与独立输出启动。
- evaluate.py：严格恢复和raw/EMA分开评估。
- test_component.py：CPU测试；reference/保存关闭组件的比较快照。
- source_manifest.json：冻结模型及训练源码校验。

其余bundle文件为依赖快照，不修改生产仓库。压缩包不含数据、权重、环境包或未公开论文。
