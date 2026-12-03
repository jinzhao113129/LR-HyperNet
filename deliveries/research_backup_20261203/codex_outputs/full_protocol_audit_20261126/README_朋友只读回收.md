# 只读回收实际全量配置

这次不训练、不提取特征、不占GPU，只把实际配置回传，确认三卡和增强设置。无需安装新依赖。

解压后在终端填写已有路径，不修改README：
```bash
export PYTHON=/原环境/bin/python
export DELIVERY=/原完整代码包/hgate_full_offline
export DATA=/现有全量H5目录
export STAGE2_RUN=/这次第45轮Stage2输出目录
export OUT=/一个不存在的新文件/full_recipe_audit_20261126.json
CUDA_VISIBLE_DEVICES="" "$PYTHON" collect_friend_audit.py \
 --delivery "$DELIVERY" --data "$DATA" --stage2-run "$STAGE2_RUN" --out "$OUT"
```
在解压目录执行。如果不在该目录，把collect_friend_audit.py写成绝对路径。
如果知道Stage-1输出目录，可额外传 --stage1-run /Stage1输出目录，回收metrics.jsonl头尾记录。没有则不填。
完成后只把OUT这个JSON发回来。代码不改H5或权重，不需要停当前任务。读取标签、mark、窗口元信息及首条样本，不全量扫描11GB训练数据；H5完整SHA本次不重算，报告会明确标注。
没有原stage1_snapshot.pth、数据清单或路径不对就直接回传报错，不用修改文件绕过。
