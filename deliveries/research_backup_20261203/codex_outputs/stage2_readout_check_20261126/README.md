# 三窗融合结果核对包

这次不用重训，也不用再提取98分钟特征。用之前已经保存的测试特征和两份权重，在CPU上算一次对照。
本包不替换旧代码。需要原完整交付包，以及完成提前Stage-2后保留下来的输出目录。

## 要比较什么
所有结果都按同一批1742条原始记录计算：
1. 第0个窗口单独分类；
2. 第1个窗口单独分类；
3. 第2个窗口单独分类；
4. 三窗各自softmax，再平均概率后分类；
5. 已训练100轮的融合头（应复核到1400/1742，即80.367%）。

单窗也按1742条记录分别统计，不拿Stage-1按5226个窗口统计的77.25%直接相减。
读取的是已保存的1080维窗口特征，经过原骨干的分类器，不运行事件编码骨干。保留的完整checkpoint只用于严格恢复原分类器。

## 放在哪里
把本包解压到独立目录，例如 $HOME/stage2_readout_check_20261126。
环境用之前跑Stage-2的Python，不下载新包、不访问网络，不需要CUDA，不占GPU。

## 填三个路径，运行一次
必须按朋友机器实际位置填写；这里不预设zhaojin或jnguan账号。

```bash
export PYTHON=/之前使用的环境/bin/python
export DELIVERY=/之前完整代码包/hgate_full_offline
export STAGE2_RUN=/之前提前Stage2的输出目录
export ADDON=$HOME/stage2_readout_check_20261126
bash "$ADDON/run_check.sh"
```

STAGE2_RUN里面应有：
- stage1_snapshot.pth：实际用于提取本次特征的第45轮快照；不要用后来被覆盖的best替代。
- features/test.h5、features/source.json。
- head/last_head.pth：已完成100轮的融合头。

不要求目录名必须含ep45；旧目录即使叫ep36，也以checkpoint内部轮数为准。工具会将实际轮数写入summary.json。
默认输出为 ${STAGE2_RUN}_readout_check_20261126。若已存在，脚本拒绝覆盖；需要重跑时显式设置新OUT：
```bash
export OUT=/一个全新的结果目录
bash "$ADDON/run_check.sh"
```

如果文件布局不同，直接指定各文件：
```bash
"$PYTHON" "$ADDON/analyze_stage2.py" \
  --delivery "$DELIVERY" \
  --features /已有特征目录 \
  --stage1 /用于提取这些特征的骨干快照.pth \
  --head /该次训练的last_head.pth \
  --out /新的分析输出目录 \
  --expected-records 1742 --threads 4
```

预期输出五行方法的正确数与准确率；具体时间以机器CPU为准，没有实测朋友机器耗时。只加载约5226×1080的已有特征和权重，不再读取全量原始事件做骨干推理。

## 发回什么
把新输出目录里的 summary.json、report.md、predictions.csv 发回来即可；predictions.npz留存备用。另告诉我启动命令。
summary.json记录每个方法成绩、相对融合头的配对McNemar和固定2000次seed42记录级bootstrap区间。统计属于探索性诊断，区间不代表跨训练种子的波动；不据这一次测试反复调融合权重。
另有“任意单窗正确”的标签辅助上限，仅用于看窗口互补，不是可部署成绩。

## 哪些情况应停下来告诉我
- 找不到实际特征对应的骨干快照：不能拿另一轮best凑。
- SHA、权重严格加载或原交付源码检查失败：不要改成strict=False。
- 缺窗、重复窗、增强变体混入测试、同记录类别冲突：工具会停止，不自行补样或删样。
- 融合头不再是1400/1742：先回传全部结果核查，不按测试成绩重新挑头。

输入只读，输出必须是新目录；不改checkpoint、H5、旧实验配置和现有训练，不提交Git。

## 本地验证
8项CPU单元测试通过：三窗排序、缺格/重复、标签冲突、有限值、统计公式、预测路由、概率均值与logit均值区分、eval不更新BN。
另用合成2记录实际跑通完整命令：严格恢复原交付分类器和融合头、输出五组结果及文件。合成测试不是实际80.37%的复核；真实1742记录需朋友运行。
可选复跑：
```bash
"$PYTHON" -m unittest discover -s "$ADDON" -p 'test_*.py' -v
```
