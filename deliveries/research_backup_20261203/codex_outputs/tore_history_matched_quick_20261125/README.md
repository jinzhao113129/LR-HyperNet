# TORE近期历史组件快测

这版不换网盘样本，也不换旧增强结果。train3596、test934、10240点保持；训练的原样及3个增强版本共14384条，4个原输入通道逐条与当前CSA训练环境的参考摘要核对，只附加12个历史通道。

旧的`raw_aware`、`grid`准备包不作为本次训练入口。当前CSA不受影响。本包不自动启动训练，不提交Git，不同步飞书。

## 增加什么信息

每个像素的正负极性各取最近3次历史，形成6个年龄和6个有效性标记。年龄采用微秒log(1+dt)，按log(150)至log(5000000)截断归一化。历史经12→32→64投影加到原输入嵌入，后续骨干、FPS和傅里叶模块不变，不开CSA、hgate或G16。

网盘H5把时间量化成10ms格，不能唯一恢复每个点的微秒身份。原样历史取时间格起点之前的事件。增强时追踪这个格的可能时间区间，反转、裁剪或抖动后，取变换后的区间下界作为查询时刻，保证不会越过任何可能的当前事件。

TORE提供同像素近期记忆的思路；点嵌入、mask、保守查询和历史流增强扩展是本次适配，不称为原文CNN复现。方法细节见PROVENANCE.md。

## 为什么还要保存特征缓存

原样4维数据仍从旧H5对应。新增历史需要读取完整原始事件，而训练时每步重新查原始文件太慢，因此预先算好、另存缓存。缓存不是重新抽取的一套样本。

旧增强的实际裁剪索引也来自服务器。Windows/Linux对相同时间戳排序可能不同，不能仅凭seed一致。准备程序对全部14384条训练输入的4维SHA逐条核对，不一致即停止，不会把“差不多”当作通过。

## 本地准备

在本包目录运行。所有输出必须新建；旧数据、权重和旧缓存不覆盖。

```powershell
D:\Pyhton\python.exe .\run_cpu_checks.py
D:\Pyhton\python.exe .\prepare_matched_cache.py --data D:/数据集/NCaltech/data --raw-zip D:/数据集/NCaltech/Caltech101.zip --records ../SECNet本地来源整理_20261125/record_recovery/record_sources.json --summary ../SECNet本地来源整理_20261125/record_recovery/summary.json --recipe ./server_legacy_recipe.json --crop-trace D:/数据集/NCaltech/server_crop_trace_20261125.h5 --output D:/数据集/NCaltech/tore_matched_k3_verified_cache_20261125
```

完成后应有train.h5、test.h5、cache_manifest.json，schema为tore_matched_cache_v1且ready=true。train14384、test934、每条10240×16。文件使用无损LZF压缩。中途失败保留partial/failure，不得手改ready。`--pilot-per-split 2`只作小样本检查，不能用于训练。

export_legacy_recipe.py及export_legacy_crop_trace.py是服务器CPU参考导出工具，读取冻结CSA包的旧增强代码，不导入Torch、不占GPU、不修改在跑程序。实际参考文件分别为server_legacy_recipe.json和单独存放的server_crop_trace_20261125.h5；后者是裁剪索引，不是新数据集。

## 服务器冒烟与快测

先复制本包与完整特征缓存。训练不再需要原始ZIP或裁剪轨迹。只使用GPU0，CSA未结束时不启动。

```bash
export CUDA_VISIBLE_DEVICES=0
/home/zhaojin/venv/bin/python smoke_gpu.py --cache /home/zhaojin/data/tore_matched_k3_verified_cache_20261125 --batch 8 --output /home/zhaojin/logs_run/tore_matched_smoke_b8.json
/home/zhaojin/venv/bin/python run_quick.py --cache /home/zhaojin/data/tore_matched_k3_verified_cache_20261125 --output /home/zhaojin/logs_run/tore_matched_pilot_s42 --smoke-result /home/zhaojin/logs_run/tore_matched_smoke_b8.json --execute
```

不带execute只核验并打印命令。五步冒烟要求有限值、历史投影有效梯度、显存至少10%余量；不够时另测batch4/累积8，不静默降配置。默认batch8/累积4、100轮、patience15、AdamW lr0.001/wd0.0001、Cosine、EMA0.999、seed42、增强3。GPU忙则退出，不终止他人进程。

续训在同一命令后加`--resume`，要求同源码/缓存/batch及last，支持整轮边界恢复。模型目录为`log/classification/tore_matched_history_s42/checkpoints/`。

## 评估

```bash
/home/zhaojin/venv/bin/python evaluate.py --checkpoint /home/zhaojin/logs_run/tore_matched_pilot_s42/log/classification/tore_matched_history_s42/checkpoints/best_checkpoint.pth --cache /home/zhaojin/data/tore_matched_k3_verified_cache_20261125 --weights raw --output /home/zhaojin/logs_run/tore_matched_best_raw.npz
```

分别评best/last的raw/EMA，使用新输出名。固定seed42、batch8和测试行序，保存logits、预测、标签、mark及缓存摘要。

先单独筛选该组件。历史最高分的batch、调度与评估条件未必相同，不能直接相减证明增益。需要时可显式使用同缓存`--mode control`，只读取前4通道；本包不自动起对照或完整训练。

## 接续入口

准备完成不等于已启动。CSA结束后，可显式执行以下命令，依次做五步冒烟、确认GPU释放、再训练；任一步失败不会接着训练：

```bash
CACHE_ROOT=/home/zhaojin/data/tore_matched_k3_verified_cache_20261125 RUN_ROOT=/home/zhaojin/logs_run/tore_matched_pilot_s42 bash run_next.sh
```

该脚本没有在本轮执行。它不是定时任务，也不会自行停止CSA或终止其他人的进程。

完整数据回读验收：

```powershell
D:\Pyhton\python.exe .\validate_ready_cache.py --cache D:/数据集/NCaltech/tore_matched_k3_verified_cache_20261125 --data D:/数据集/NCaltech/data --recipe ./server_legacy_recipe.json --output ./cache_acceptance.json
```
