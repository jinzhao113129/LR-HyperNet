# 提前Stage-2验证增量包

这次只发本压缩包。原来的完整代码、环境和数据继续使用，不要覆盖Stage-1目录，不需要下载依赖。
本包是在已有 stage2_pipeline.py 外增加提前入口，解除“必须150轮last”的限制；并非新造官方Stage-2。

## 本次做什么
Stage-1继续150轮。另取第36轮best的raw快照，冻结骨干，提取三个30ms窗口特征，训练原交付包的注意力加权拼接头。只更新头，不更新骨干或BN统计。结果标为提前验证；150轮raw last仍用于之后的正式实验。

## 先确认资源
只使用获准且空闲的一张GPU。不要直接叠加到Stage-1训练卡上，也不要kill训练。如果实例只有三张卡且三张均在跑Stage-1，无法安全同时开：需要额外实例/空闲卡，或另行协调调度，不能靠本脚本变出显存。

## 放置与路径
解压本包到任意独立目录，例如 $HOME/stage2_early_addon_20261125。
先找到上次完整交付目录：里面应有 common.py、data_io.py、train_ddp.py、stage2_pipeline.py、source_manifest.json、frozen/。
命令中的三个绝对路径必须按机器实际位置填写，不能照抄占位符。数据目录是现有全量train.h5/test.h5/dataset_manifest.json所在目录，不是原始ZIP目录。

```bash
export PYTHON=/你的环境/bin/python
export DELIVERY=/上次完整交付包/hgate_full_offline
export DATA=/现有全量H5目录
export BEST=/Stage1输出目录/best_checkpoint.pth
export OUT=/新的输出目录/stage2_early_best_ep36
export ADDON=$HOME/stage2_early_addon_20261125
export CUDA_VISIBLE_DEVICES=空闲且获准的物理GPU编号
nvidia-smi
"$PYTHON" -m unittest discover -s "$ADDON" -p 'test_*.py' -v
```

若best已经被后续更高分覆盖，入口会因轮数不是36而停止。优先使用保留的第36轮副本；若没有，则明确决定使用当前best，并按实际完成轮数设置 EXPECTED_EPOCH，不要把后续权重称作第36轮。

## 先冒烟，再完整提取
```bash
export EXPECTED_EPOCH=36
"$PYTHON" "$ADDON/early_stage2.py" smoke   --delivery "$DELIVERY" --data "$DATA" --stage1 "$BEST"   --expected-epoch "$EXPECTED_EPOCH" --out "${OUT}_smoke"
```
应生成smoke.json且passed=true。它用4条真实10240点输入做冻结骨干前向和头反传；头的三窗输入临时复制，仅用于形状检查，不代表三窗配对正确或效果有效。

```bash
"$PYTHON" "$ADDON/early_stage2.py" extract   --delivery "$DELIVERY" --data "$DATA" --stage1 "$BEST"   --expected-epoch "$EXPECTED_EPOCH" --batch 4 --out "$OUT"
```
输出stage1_snapshot.pth、early_source.json以及features/train.h5、test.h5、source.json。快照复制前后检查SHA；源best在复制期间变化会失败。特征记录mark/window/variant，骨干提取使用eval和no_grad。预期窗口特征1080维。

## 训练与评估
```bash
"$PYTHON" "$ADDON/early_stage2.py" train --delivery "$DELIVERY"   --features "$OUT/features" --out "$OUT/head"
"$PYTHON" "$ADDON/early_stage2.py" evaluate --delivery "$DELIVERY"   --features "$OUT/features" --head "$OUT/head/last_head.pth" --out "$OUT/evaluation"
```
沿用原头：100轮SGD，lr0.1、momentum0.9、wd1e-4、Cosine、seed42、batch128，训练记录中按mark留10%验证。同一mark的增强版本留在同侧。使用100轮last头评估，不按测试集挑头。缺窗/类别冲突会报错，不静默补窗或丢样本。注意力加权拼接是重建假设，不是官方3240维语义已经证实。

完整顺序可用包内run_all.sh；先填好上述环境变量，再：
```bash
nohup bash "$ADDON/run_all.sh" > "${OUT}_launcher.log" 2>&1 < /dev/null &
```
不使用torchrun启动这个单卡入口。OUT及各子目录必须不存在；失败保留产物，不覆盖重跑。改用新的OUT排错。头训练暂不支持断点续训。

## 报错与回收
- 轮数不符：查看实际best轮数；不要修改checkpoint内部epoch。
- 数据fingerprint不符：确认使用Stage-1同一dataset_manifest.json及其H5；不要改校验绕过。
- 缺三窗：回收窗口清单和skip清单，先查配对，不自行造数据。
- strict加载失败：说明原交付依赖/模型版本不一致，返回报错和版本，禁止strict=False。
- OOM：先确认没有和Stage-1共卡；再仅调提取batch，记录实际值。
- 无空闲GPU：先协调资源，不停止当前Stage-1。

回传：early_source.json、features/source.json、head/split.json、100轮训练日志、evaluation/test.json、启动命令、GPU编号。保留stage1_snapshot.pth及last_head.pth。
Stage-1单窗成绩与提前Stage-2三窗成绩分开报告，不称官方82.4%精确复现。

## 本地已验收与待验收
已通过：Python语法、5项CPU测试（配方/轮数/数据边界及快照复制）。
未实测：朋友机器的GPU冒烟、全量提取、窗口实际配对、头训练和准确率；不承诺涨分。
本包不含数据、权重、密码、环境包，不修改原交付文件，也不修改正在训练的代码。
