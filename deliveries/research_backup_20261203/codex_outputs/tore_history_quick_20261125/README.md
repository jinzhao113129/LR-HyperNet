# TORE近期历史编码快测

本包准备给SECNet增加同像素近期事件历史，不替换骨干。代码位于独立副本，未部署到服务器，未启动训练，也不影响正在运行的CSA。

**当前不能直接起训练：真实数据的逐点来源尚未恢复。** `data_audit.json`记录本轮实测。代码和CPU测试可以运行；历史特征导出、GPU冒烟和训练必须等待来源清单通过校验。

## 方法

参考[TORE论文](https://arxiv.org/abs/2103.06108)和[作者代码](https://github.com/bald6354/tore_volumes)，每个像素的两种极性分别保存最近3个真实事件。对当前事件先查询、再插入队列，得到6维历史年龄；增加6维mask区分缺失历史。

时间使用微秒。年龄为`log(1 + 当前时间 - 历史时间)`，在`log(150)`与`log(5000000)`之间截断，再固定归一化到[0,1]。缺失位置年龄为1、mask为0。原4维输入不变，12维附加信息经`12→32→64`投影加到原嵌入。FPS、邻域、傅里叶模块仍只使用原4维坐标与特征流程。

K=3和时间上下限来自所核对原文；逐事件查询、mask、归一化和SECNet投影是本次适配，不称原文CNN复现。没有空间近邻扩张，没有学习核或额外损失。该输入历史是因果的，整个离线SECNet不因此变成流式因果网络。

## 已核实与数据门槛

- 本地原始数据为`D:/数据集/NCaltech/Caltech101.zip`，H5为同目录`data/train.h5`和`data/test.h5`。
- H5形状为3596/934条、10240点、4通道，SHA与之前快测数据一致。
- train/test首条记录均只有30个归一化时间值，接近0、1/29、…、1。仅凭这一点不能确认物理窗口是30ms或300ms，更不能直接乘300ms构造微秒历史。
- 类别按目录排序及三个官方30ms窗口只是本次诊断假设。首条记录在假设类别的800个原始文件中没有完整匹配；这不证明全库无法对应。
- 没有采样时记录的原始事件索引。毫秒量化可能把多个微秒事件映射到同一观测值，不得任取第一个匹配。

训练准备需要完整来源清单：原始文件名、类别映射、窗口边界、逐点真实事件索引及时间归一化参数。字段见`PROVENANCE.md`。数据导出严格拒绝猜测清单。不能恢复时，下一步应查原始生成记录，或另行决定重建数据并重跑匹配对照；本包不自动更换数据协议。

## CPU验证

Windows PowerShell，在本包目录执行：

```powershell
D:\Pyhton\python.exe .\run_cpu_checks.py
```

结果在`test_results.json`和`cpu_test.log`。包括FIFO与极性隔离、未来事件排除、重复补点、五种增强、数据泄漏与SHA、真实SECNet反传、旧路径一致性、骨干初始化一致性，以及模型/AdamW/调度器/RNG恢复后的下一步一致性。真实数据导出及GPU测试不能用这些CPU测试代替。

只读数据诊断命令如下；输出必须是新路径：

```powershell
D:\Pyhton\python.exe .\audit_data.py --data D:/数据集/NCaltech/data --raw-zip D:/数据集/NCaltech/Caltech101.zip --output audit_recheck.json
```

## 来源通过后生成缓存

以下Linux路径为部署模板，先把本包、源H5、原始压缩包及核实的来源清单复制到相应位置。`provenance.json`目前不存在，不要拿示例填成真实清单。

```bash
python prepare_cache.py \
  --data /home/zhaojin/pi2/data \
  --raw-zip /home/zhaojin/data/Caltech101.zip \
  --manifest /home/zhaojin/data/tore_provenance/provenance.json \
  --output /home/zhaojin/data/tore_history_cache_v1
```

缓存逐条写入，预估float32特征主体约10GB，另预留源数据和临时空间；新导出建议至少20GB空闲。完成后应有train14384条、test934条、每条10240×16，以及`cache_manifest.json`中`ready=true`。中途失败保留partial/failure文件；不得改ready字段强行启动，换新输出目录重试。

训练原样部分前4通道必须逐点对应原H5。新增3个增强版本在完整原始窗口上执行2–3种既有算子的组合，然后重建历史、再采样。保留裁剪、时间反转、极性翻转、时间抖动、丢弃五类操作，但其具体样本**不是旧augment_data的逐字节复现**。后续判断组件收益需要同一新缓存的control。

## GPU冒烟与快测入口

仅在GPU0获准且空闲、CSA已结束后执行。不要现在运行这些命令。

```bash
export CUDA_VISIBLE_DEVICES=0
/home/zhaojin/venv/bin/python smoke_gpu.py \
  --cache /home/zhaojin/data/tore_history_cache_v1 --batch 8 \
  --output /home/zhaojin/logs_run/tore_history_smoke_b8.json
```

五步使用真实10240点及真实标签，只检查稳定性、梯度和效率，不挑结果最好的样本。显存至少留10%；不通过则独立测batch4，对应累积8。CUDA错误或非有限值直接失败，不自动降配置后声称原配置通过。

```bash
/home/zhaojin/venv/bin/python run_quick.py \
  --cache /home/zhaojin/data/tore_history_cache_v1 \
  --output /home/zhaojin/logs_run/tore_history_pilot_s42 \
  --smoke-result /home/zhaojin/logs_run/tore_history_smoke_b8.json --execute
```

默认只打印并校验，`--execute`才启动。100轮、patience15、batch8/累积4、AdamW lr0.001/wd0.0001、Cosine、增强3、EMA0.999、seed42；不带CSA、hgate或G16。沿用原训练器0.2标签平滑交叉熵。

需要后台运行时在完整命令前加`nohup`，末尾加`> 新日志路径 2>&1 < /dev/null &`。输出目录不得复用。续训使用同一完整命令加`--resume`，需原last、完整随机状态以及一致配置；仅支持整轮边界接续，不承诺中断半轮逐步恢复。

如需匹配对照，先对`smoke_gpu.py`加`--mode control`另行冒烟，再给`run_quick.py`加`--mode control`和新的输出目录及对应冒烟结果。它读取同一缓存的前4通道；不自动启动第二轮实验。

## 收尾

```bash
/home/zhaojin/venv/bin/python evaluate.py \
  --checkpoint /home/zhaojin/logs_run/tore_history_pilot_s42/log/classification/tore_history_s42/checkpoints/best_checkpoint.pth \
  --cache /home/zhaojin/data/tore_history_cache_v1 \
  --weights raw --output /home/zhaojin/logs_run/tore_history_best_raw.npz
```

分别更换best/last、raw/ema及新输出文件。评估固定seed42、batch8和行序，保存logits、预测、标签、mark、row及缓存摘要。报告准确率、错误数、时间和显存。历史最高值只作筛选参考，不作为同条件增益。

本包不自动接续训练，不修改生产代码或旧结果，不提交Git，不调用HPC Claude。
