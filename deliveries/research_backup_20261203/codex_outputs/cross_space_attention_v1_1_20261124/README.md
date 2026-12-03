# CSA v1.1：固定几何三臂pilot

更新：2026-11-24。独立代码副本，不改原包、生产仓库或融合实验。不提交Git。按用户最新要求，不调用HPC Claude；代码由当前助手复核。

## 实验问题
A关闭CSA；B/C开启相同CSA，所有初始化、映射、聚合值及Q/K/V路径相同，只切换邻接距离。两臂均先映射到Poincare球，B在球坐标上使用欧式距离，C使用双曲距离。因此B不是未经映射的原始欧式网络，本轮仅隔离距离公式效应。

模块仅位于SECNet最后stage，64维、4头、16图邻居。固定曲率0.4、残差0.1、温度1.0，以buffer保存并在EMA中直接复制。可学习参数接口保留，必须显式启用 --csa_learnable；pilot不开启。既有0.25输入缩放保留，不加入门控或G16。

## 固定配置
train3596/test934，10240点，增强3，batch4/累积8，AdamW，lr0.001，wd0.0001，100轮，Cosine，patience15，seed42，EMA0.999，FP32。raw验证决定best，EMA另行评估。当前训练器沿用测试集早停与best选择，因此该pilot不是完全未参与模型选择的独立最终测试；不在测试结果上反复调参。

## 准备与运行
依赖沿用现有SECNet环境。CPU测试：
```powershell
D:/Pyhton/python.exe -m unittest discover -s . -p "test*.py" -v
```
在包目录中运行，以下Linux示例均为命令准备，尚未启动：
```bash
# 仅打印计划
python run_pilot.py --variant hyperbolic --data-path /home/zhaojin/pi2/data --output-root /home/zhaojin/runs/csa_pilot_hyperbolic_s42
# GPU冒烟：必须选到空闲且获准使用的设备
CUDA_VISIBLE_DEVICES=0 python smoke_gpu.py --data /home/zhaojin/pi2/data --output /home/zhaojin/logs_run/csa_v11_smoke/result.json
# 冒烟通过后，分别开启；不要并发占同一张卡
CUDA_VISIBLE_DEVICES=0 python run_pilot.py --variant baseline --data-path /home/zhaojin/pi2/data --output-root /home/zhaojin/runs/csa_pilot_baseline_s42 --execute
```
B/C将variant分别换为euclidean/hyperbolic，并更换输出目录。未设置CUDA_VISIBLE_DEVICES时扫描空闲卡；显式设置则仅考虑允许的卡，保持其顺序，记录物理UUID与逻辑编号。任何卡忙时不强行占用、不kill。用户目前只允许GPU0，因此实际远端执行必须保留CUDA_VISIBLE_DEVICES=0，不因GPU1看起来空闲就使用。

启动器校验所有Python源码SHA，流式计算train/test H5 SHA。manifest记录配置、命令和实际设备。新增源码后须重新冻结清单，不允许启动时静默更新哈希。

## 诊断与评估
每轮输出[CSA-DIAGNOSTICS] JSON。首次训练批次被固定为后续每轮诊断批次；在eval模型副本上运行，独立固定种子并恢复Python/NumPy/Torch随机状态，不更新原模型BN。恢复训练后诊断批次重新取首批，须注意跨恢复点的机制曲线不完全连续。

图权重支持数16，无头；多头注意力支持数默认512，单独记录4头。分别报告平均熵与平均exp(H)，不能把ln16门槛用于512中心注意力。训练峰值和包含模型副本诊断的峰值分开。同步前后向耗时不含optimizer.step，梯度为当时尚未撤销累积缩放的梯度范数。额外诊断开销不计入该耗时；五步冒烟另测含优化器的完整单步时间。

```bash
python evaluate.py --checkpoint /absolute/best_checkpoint.pth --data /home/zhaojin/pi2/data --output /absolute/raw.npz --weights raw --seed 42 --batch 4
python evaluate.py --checkpoint /absolute/best_checkpoint.pth --data /home/zhaojin/pi2/data --output /absolute/ema.npz --weights ema --seed 42 --batch 4
python compare_paired.py /absolute/B_raw.npz /absolute/C_raw.npz
```
三臂使用相同推理seed、batch和数据SHA。配对工具报告改善/伤害数、差值及双侧精确McNemar。checkpoint严格加载；v1的可学习标量权重布局不同，不自动迁移旧包权重。

## 验收与边界
CPU检查固定常量、EMA、两臂距离隔离、旧路径、前反向、严格恢复、设备选择及诊断随机流。GPU冒烟每臂真实10240点batch4、五步训练；检查NaN/Inf、梯度、参数量、训练与诊断峰值及同步耗时。五步短测不替代整轮吞吐，顺序和冷启动会影响结果。

主终点C-B >=0.8pp且McNemar p<0.05；B/C至少一臂相对A提升>=0.8pp。A与历史58.565相差超过3pp仅触发核查，不自动判代码错误。期望训练步耗时增幅<=20%、完整诊断也不超过24GB。参数增幅据实测，不强行对齐4.71%。图熵2.70/有效邻居13仅作机制观察，高熵不单独判无效。单种子只能给pilot证据。

GPU测试尚待空闲资源，未启动三臂训练。原融合训练保持运行。

## 11月24日接续更新
新增run_pipeline.py：等待融合正常结束，固定条件评估best/last的raw/EMA，然后逐进程测试三臂batch4/8/16。只允许GPU0，三臂共用最慢臂吞吐最高、至少10%显存余量且额外耗时不超20%的配置。无共同可行配置、非OOM错误或融合异常退出均停止。测速通过后按baseline、euclidean、hyperbolic串行运行100轮pilot并评估；所有输出在新的pipeline根目录。不会自动启动组合或多seed。

冻结batch入口为run_pilot.py --batch 4|8|16，累积自动32/batch；不再沿用README早期的固定batch4假设。融合评估仍固定batch4。输出逐步记录到pipeline日志、各步log、benchmark/progress.json及paired_results.json。
