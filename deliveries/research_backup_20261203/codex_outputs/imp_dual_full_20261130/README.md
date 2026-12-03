# 原IMP-SNN双分支：N-Caltech101全量交付

只训练原IMP双分支，不加双曲门控、Lorentz、G16、CSA。原轻量网络代码直接迁移；SNN为16段128×128计数图、可学习初始膜电位，两路投影拼接分类。训练使用16步标签平滑CE均值，测试使用16步logits均值。不是官方IMP或SECNet精确复现。

全量10240点重建协议：三30ms窗35–65/135–165/235–265ms；原始记录先划分，训练原样/裁剪/时间反转，62703/5226为历史预期，验收以dataset_manifest.json实际记录为准。已有全量H5若缺manifest，先按register_existing_h5.py帮助注册并核验，不能用轻量H5冒充全量。原始数据验证和生成入口保留，具体数据/离线环境操作见DATA_ENV_REFERENCE.md中相应章节；其中旧门控训练命令不适用于本包。

固定150轮、AdamW lr.001/wd.0001、Cosine150、seed42，不早停、不EMA、无额外在线增强。三卡DDP每卡batch4/累积3，有效36，SyncBN统计与轻量不同。无Slurm依赖，使用已经创建的Linux GPU实例和现有离线环境，不猜测驱动/CUDA版本，无新增外部依赖。

## 校验、单卡／三卡测速

```bash
cd /实际解压目录/imp_dual_full_20261130
PY=/实际环境/bin/python
DATA=/实际全量H5和manifest目录
ROOTOUT=/实际新结果父目录
$PY cpu_test.py
$PY preflight.py --data "$DATA" --require-three
# 单卡测速：有效batch36；若batch12显存不够可改4/累积9，明确记录不同SyncBN口径
CUDA_VISIBLE_DEVICES=0 $PY -m torch.distributed.run --standalone --nproc_per_node=1 train_ddp.py --mode benchmark --data "$DATA" --out "$ROOTOUT/imp_bench1" --batch-size 12 --accum 3 --steps 5
# 三卡五步：另含两步预热，必须预留10%显存
CUDA_VISIBLE_DEVICES=0,1,2 $PY -m torch.distributed.run --standalone --nproc_per_node=3 train_ddp.py --mode benchmark --data "$DATA" --out "$ROOTOUT/imp_bench4" --batch-size 4 --accum 3 --steps 5
```

只将CUDA_VISIBLE_DEVICES设为获准且空闲卡，不占别人作业。单卡OOM不影响独立三卡验收，须记录，不能承诺四倍速度。确认benchmark.json的passed=true且三分支有效梯度后再训练；三卡实测目前未完成。

## 从零训练／恢复／单窗测试

```bash
CUDA_VISIBLE_DEVICES=0,1,2 $PY -m torch.distributed.run --standalone --nproc_per_node=3 train_ddp.py --data "$DATA" --out "$ROOTOUT/imp_full_s42" --benchmark-report "$ROOTOUT/imp_bench4/benchmark.json"
# 中断后同配置、同数据、同三卡恢复完整epoch；不支持精确恢复半轮
CUDA_VISIBLE_DEVICES=0,1,2 $PY -m torch.distributed.run --standalone --nproc_per_node=3 train_ddp.py --data "$DATA" --out "$ROOTOUT/imp_full_s42" --resume "$ROOTOUT/imp_full_s42/last_checkpoint.pth"
# best和last分别评估，使用不同输出目录
CUDA_VISIBLE_DEVICES=0,1,2 $PY -m torch.distributed.run --standalone --nproc_per_node=3 train_ddp.py --mode evaluate --data "$DATA" --out "$ROOTOUT/imp_eval_best" --checkpoint "$ROOTOUT/imp_full_s42/best_checkpoint.pth"
```

只主进程保存best/last，checkpoint包含双路模型、优化器、调度、epoch、各rank随机流和数据/代码指纹。测试按rank切片不补齐，不重复不遗漏窗口。更改world或配置禁止直接续训。原始数据可重生成，不把seed固定的重建划分称作者原划分。

## 可选自建三窗Stage-2（单独启动）

只接受完成150轮raw last，不在Stage-1失败后自动接续。冻结完整双路骨干，在融合分类器前提取16步平均的512维联合特征；按mark/window/variant拼成三窗，再训练独立头。不是原门控1080维特征，不加载旧头。单窗与三窗原始记录级分开报告。

```bash
CUDA_VISIBLE_DEVICES=0 $PY stage2_pipeline.py extract --data "$DATA" --stage1 "$ROOTOUT/imp_full_s42/last_checkpoint.pth" --out "$ROOTOUT/imp_features" --batch 4
CUDA_VISIBLE_DEVICES=0 $PY stage2_pipeline.py train --features "$ROOTOUT/imp_features" --out "$ROOTOUT/imp_stage2"
CUDA_VISIBLE_DEVICES=0 $PY stage2_pipeline.py evaluate --features "$ROOTOUT/imp_features" --head "$ROOTOUT/imp_stage2/last_head.pth" --out "$ROOTOUT/imp_stage2_test"
```

Stage2权重实际文件名以脚本输出为准，首次操作先看`--help`。回收launch/data_check、manifest、各轮日志、best/last、单卡/三卡benchmark、单窗评估与可选Stage2来源/结果。CPU检查与GPU、多卡验收分别报告，不写成已经通过。

## 逐样本结果回收

分别对raw best/last用新OUT运行：
```bash
CUDA_VISIBLE_DEVICES=0 $PY predict_windows.py --data "$DATA" --checkpoint "$ROOTOUT/imp_full_s42/best_checkpoint.pth" --out "$ROOTOUT/imp_best_predictions" --batch 4
```
保存所有窗口与记录logits/标签/mark，附三窗logits平均结果；这与学习的Stage2融合头分开报告。

## 本地验证状态

8项CPU测试通过，27个Python文件语法通过；真实10240点单条CPU前向通过，参数量13932553。小尺寸五步反传和恢复通过，完整尺寸GPU反传与三卡均未验收。全量包的CPU前向使用轻量H5中的真实单条10240点样本，仅验证形状和数值，不证明全量数据通过。

资源分配：全量GPU0/1/2，快测GPU3（按实际获准卡号替换）。两项可并行，不共享卡。三卡每卡4、累积3，全局有效batch36，区别于旧四卡有效32；学习率等其余配方不变。按nvidia-smi确认三张全量卡。
