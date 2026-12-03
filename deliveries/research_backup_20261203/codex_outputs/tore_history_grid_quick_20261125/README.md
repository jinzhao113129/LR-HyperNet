# TORE时间格历史快测

本包是SECNet的独立轻量组件准备包，不改正在运行的CSA。它保留旧H5的原样输入、训练/测试记录及10240点预算，从对应原始事件文件补充同像素历史。

## 为什么用时间格起点

4530条H5记录已全部找到原始文件对应，全部46387200个点都支持300ms窗口、10ms量化关系。但21.60%的采样点不能唯一恢复微秒事件身份。因此本包不猜索引，而是将原样点的`t×29×10000`微秒作为查询时刻，只取严格早于该时刻的历史。它早于或等于所有可能的当前事件，不读取未来。

每像素正负极性各保存3次历史，输出6个年龄与6个mask。年龄使用微秒的log(1+dt)，按log(150)和log(5000000)截断，再归一化。12维历史经小投影加到原输入嵌入，FPS和傅里叶主干仍读取原4维输入。该查询定义、mask与点嵌入是TORE启发的适配，不是恢复作者原始微秒采样，也不是原文CNN复现。

## 增强与对照

原样块前4通道与现有H5逐元素一致。另3个版本在完整原始事件上执行裁剪、时间反转、极性翻转、抖动、丢弃中的2–3个算子，再采样；历史始终从变换后的事件流重算，查询仍取变换后物理时间的10ms格起点。重复补点不写入历史。

增强算子族和版本数保留，具体增强样本不与历史augment_data逐字节相同。`--mode control`从同一缓存只读取前4通道，供需要时做匹配对照；不自动启动对照。历史58.565%、66.06%等只作筛选参考，不能据差值直接认定组件收益。

## 准备数据

在本目录运行。路径可改，输出必须为新目录；原数据和来源恢复表不覆盖。

```powershell
D:\Pyhton\python.exe .\prepare_grid_cache.py --data D:/数据集/NCaltech/data --raw-zip D:/数据集/NCaltech/Caltech101.zip --records ../SECNet本地来源整理_20261125/record_recovery/record_sources.json --summary ../SECNet本地来源整理_20261125/record_recovery/summary.json --output D:/数据集/NCaltech/tore_grid_k3_cache_20261125
```

`--pilot-per-split 2`可先生成小样本验收缓存；它的ready永远为false，启动器不能拿它训练。完整缓存应为train14384条、test934条、每条10240×16，完成后有`cache_manifest.json`且ready=true。逐条写入、LZF压缩；失败保留partial和原因，不允许手改ready绕过检查。建议预留至少12GB空闲。

## CPU检查

```powershell
D:\Pyhton\python.exe .\run_cpu_checks.py
```

包括真实SECNet前反向、关闭路径一致、初始化一致、恢复、严格raw/EMA加载，以及矢量化历史与独立慢参考逐元素一致、五种增强后因果边界。实测见test_results.json，不将CPU通过写成GPU通过。

## GPU冒烟与训练

只在CSA结束、GPU0空闲后执行，当前不启动。先复制完整源码包及完整特征缓存到服务器；训练不再需要原始ZIP。沿用现有venv，不新增CUDA扩展。

```bash
export CUDA_VISIBLE_DEVICES=0
/home/zhaojin/venv/bin/python smoke_gpu.py --cache /home/zhaojin/data/tore_grid_k3_cache_20261125 --batch 8 --output /home/zhaojin/logs_run/tore_grid_smoke_b8.json
/home/zhaojin/venv/bin/python run_quick.py --cache /home/zhaojin/data/tore_grid_k3_cache_20261125 --output /home/zhaojin/logs_run/tore_grid_pilot_s42 --smoke-result /home/zhaojin/logs_run/tore_grid_smoke_b8.json --execute
```

默认100轮、patience15、batch8/累积4、增强3、AdamW lr0.001/wd0.0001、Cosine、EMA0.999、seed42。从零训练，不开CSA、hgate、G16。五步冒烟检查非有限值、真实梯度、耗时、显存，至少留10%余量；不够则单独测batch4/累积8。启动器默认只打印计划，execute才占卡，GPU忙则退出，不杀进程。

续训在同一完整命令上加`--resume`；需相同源码、缓存、batch及last，支持整轮边界恢复。评估用evaluate.py，分别处理best/last、raw/EMA，固定seed42和batch8，保存logits/预测/标签/mark/行号。模型目录名为`tore_history_s42`；control目录名为`tore_control_s42`。

本包不自动接续线上训练，不改旧包或生产代码，不提交Git，不同步飞书。来源恢复表是数据溯源材料，不是带标签选点结果。
