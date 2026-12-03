# 受AGCN启发的简化全局读出原型

仅在独立副本修改尾部max+mean，其余骨干不变。不是AGCN复现，不含多层回传、GMM或point/voxel双图。位置与CSA不同，但同属全局汇总功能。

## 实现
输入[B,S,C]；token作Q，原特征作K，Linear特征作V。attention模式通过softmax(QK/sqrt(C))汇总，mean模式用均匀权重。两模式均加token偏置，并通过同一个结构的Linear(C,2C)投影，保留原分类器输入维度。K不另加投影，属于任务书允许的轻量加权聚合。
mean模式中的token是可学习全局偏置，不能选择中心；它用来控制新增投影和参数，不是完全去掉所有可学习参数。
两模式参数量相同，但计算量不完全相同。实际C=540时均新增876960个参数（需以代码输出为准）；不是无代价模块。off不创建模块、不消耗初始化随机数。

## 开关
复用bundle/tools/train_frequency_ncaltech.py，新增 --global_readout off/attention/mean。
默认off；不要再传 --cross_space_attention、--hyperbolic_gate 或 --remote_g16。
快测协议拟与当前CSA保持batch8/累积4、100轮、patience15、增强3、EMA.999、seed42。58.565历史值不是本轮匹配对照。
示例参数（仅说明，不是自动执行入口）：
--num_point 10240 --num_category 101 --batch_size 8 --grad_accum 4 --epoch 100 --patience 15 --early_stop_metric acc --learning_rate 0.001 --optimizer AdamW --decay_rate 0.0001 --augment 3 --ema 0.999 --seed 42 --global_readout attention
需按现有训练器填写data_path、独立log_path/log_dir/log_name，固定PYTHONPATH到本包bundle及models；三模式各用新目录。不要直接在共享工作目录试跑。
extract_preds.py按checkpoint中global_readout重建，strict加载；新增开关纳入训练恢复检查。已补独立run_pilot.py、run_pipeline.py和evaluate.py，不修改任何现有队列。

## CPU验收
D:/Pyhton/python.exe -m unittest discover -s codex_outputs/global_readout_quick_20261126 -p test_readout.py -v
11项通过，其中6项模型检查：多尺寸梯度、均匀退化、排列不变、两模式参数结构相同、关闭时初始化随机流/完整前向逐位一致、开启时完整小规模骨干反传和strict恢复。
完整骨干CPU用128点及缩小FPS组数；不是10240点GPU验收。
所有Python语法检查通过。GPU实际显存、吞吐、全尺寸5步稳定性、训练收益、raw/EMA逐样本配对评估尚待验证。
启动准备已完成，尚未部署或启动队列，不占当前TORE的GPU。真实GPU冒烟、效率和训练仍待验收。实验记录已补本地同步稿，未直接写飞书。

来源：豆包修订任务书 SECNet下一项组件调研_20261125.md；基于cross_space_attention_single_20261124的冻结bundle独立复制。只改三个接线文件并新增global_token_readout.py，其余副本保留原貌。changes.diff列出接线差异。

## 完整启动与接续（仅准备，尚未执行）
默认dry run不会创建输出或占GPU：
```bash
python run_pipeline.py --data /home/zhaojin/pi2/data --output /home/zhaojin/logs_run/global_readout_pilot_20261126
```
经审查后，在Linux上显式--execute，才会等待前序完成、五步冒烟、单组attention训练及best/last的raw/EMA固定seed42、batch8评估：
```bash
CUDA_VISIBLE_DEVICES=0 nohup /home/zhaojin/venv/bin/python -u run_pipeline.py \
 --data /home/zhaojin/pi2/data \
 --output /home/zhaojin/logs_run/global_readout_pilot_20261126 \
 --after-state /home/zhaojin/logs_run/tore_after_csa_queue_20261126/state.json \
 --expected-upstream /home/zhaojin/logs_run/tore_matched_pilot_s42 \
 --variants attention --execute > /home/zhaojin/logs_run/global_readout_queue_20261126.log 2>&1 < /dev/null &
```
这条命令是待部署后的示例，当前远端没有本包，不要直接执行。
需要匹配对照时显式指定 --variants baseline attention mean；默认不自动启动三次训练。
各模式先各做五步GPU冒烟，训练启动检查同数据SHA、同源码SHA、同batch和GPU UUID；显存至少留10%。实测效率写入结果，不预设低于20%开销。逐样本预测保留raw/EMA、标签及测试数据SHA，用于后续配对比较。
无匹配baseline前，单组训练不能据历史58.565%直接认定模块收益。注意力与平均模式参数相同，baseline参数较少。
前序失败会停止；等待本身不占GPU。新实例或进程被平台回收后，不保证队列仍存活，需要核对实际进程，不凭state文件认定在跑。

新增5项CPU检查：三模式命令仅开关不同、上游失败不可接续、完成必须有正确last、GPU0忙不切GPU1、源码篡改被拒绝。启动dry-run已通过，无训练输出创建。
