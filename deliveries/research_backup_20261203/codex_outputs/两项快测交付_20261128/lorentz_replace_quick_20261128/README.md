# SECNet末阶段Lorentz交互替换快测

本轮只准备一个独立单路实验：保留分组、邻居聚合和空间/时间傅里叶，在最后阶段用Lorentz交互块替换原全局池化门控。不开双曲门控、G16、CSA、SNN或新损失。它与SDNA双分支是两项实验，不能把两个包的代码合并运行。

## 改在哪里

```text
前两个阶段：保持既有SECNet
最后阶段：分组 → 空间傅里叶 → 原邻居注意力汇总 → 时间傅里叶 → 局部卷积/BN
          原来：全局均值池化 → group_conv/BN → sigmoid → 乘局部特征
          本轮：Lorentz交互块 → 原max+mean读出 → 原分类头
```

替换块把每个中心特征投影到64维，在曲率c=0.4的Lorentz模型上处理：

1. 空间坐标补齐time-like维，满足`-x0²+sum(xs²)=-1/c`。
2. Q/K/V由完整Lorentz坐标线性变换生成，再补齐流形坐标（HTC）。
3. space-like坐标用正值聚焦核，按`Q(KᵀV)/(Q sum(K))`线性汇总。4头、每头16维，不建立中心数平方的注意力图。
4. 输出投影、前馈层使用HTC；归一化和激活后重新满足流形约束（HRC）；块内残差使用归一化Lorentz中点。
5. 最后用原点log映射回欧氏，再投影到540维交给原读出。

time-like只是几何坐标，不代表原始事件时间，也不构成事件因果保证。

该块借鉴Hypformer（KDD2024）的HTC/HRC与线性注意力，不是完整Hypformer复现。采用固定同曲率、p=2聚焦核、温度1、单块64维瓶颈；无曲率切换、额外位置编码、GNN或外部预训练。曲率以buffer保存，不参与AdamW衰减。

## 为什么不是重跑旧组件

| 旧方案 | 与本轮区别 |
|---|---|
| hyperbolic_attention | 旧版中心间负双曲距离softmax＋0.1欧氏残差，本轮不使用距离softmax，不额外堆分支 |
| hyperbolic_fusion | 旧版每组邻居做双曲并行聚合，本轮不改组内聚合，只替换最后阶段global fusion |
| CSA | 旧版双曲邻域生成Q、欧式K/V的附加支路，本轮Q/K/V都经HTC，内部有流形约束和中点残差 |
| hyperbolic_attention_full | 历史P0规格是exp QKV＋距离注意力＋0.1残差；本地只找到设计稿，未找到同名实现或结果。本轮位置、算子、残差均不同 |

不能写成“以前从未做过双曲编码器”。查重只说明本地未找到本轮精确版本，不能证明所有服务器历史均未运行。

完整模型1,739,623参数，替换块108,884；原准备包基础网络1,925,849，净减少186,226。参数数目改变，任何结果先解释为结构替换收益，不能仅凭成绩归因于双曲空间。成本降低不是本轮主目标，主目标是固定协议下的分类准确率。

## 数据和训练协议

仍用项目N-Caltech101百度轻量单窗，train3596/test934、10240×4，t/x/y/p、极性±1。原增强3扩到14384训练条目。使用`expected_data.json`核对SHA；不要用CIFAR或全量H5。

seed42；100轮；raw连续15轮无提升早停；AdamW lr0.001/wd0.0001；Cosine100；标签平滑正确类0.8、其他0.2/100；EMA0.999；FP32；默认batch8/累积4，有效batch32。保留best/last，最终固定seed42评估raw/EMA及逐样本预测。历史成绩仅作参考，不自动启动基础组。

## 怎么运行

环境与原快测相同：Python3.10+、CUDA版Torch2.2+、NumPy、h5py，无新依赖。包不含数据或权重，不需要联网。本机CPU验证用`D:\Pyhton\python.exe`和Torch2.12.0+cpu，不等于Linux GPU环境已验证。

路径必须换成实际绝对路径，物理GPU编号须为获准使用的卡。

```bash
cd /实际解压目录/lorentz_replace_quick_20261128
PY=/实际环境/bin/python
DATA=/实际轻量数据目录
OUT=/实际结果目录/lorentz_replace_s42
GPU=1
export PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
$PY verify_cpu.py
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
$PY benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
```

测速会依次在独立进程测batch4/8/16的5步完整10240点前反向，不训练；输出`benchmark.json`及日志。显存保留10%余量，检查替换块非零梯度，失败不启动训练。新模块实际显存和吞吐【待验证】，不预先承诺比旧版快。

选定batch后冻结。例：batch8通过，则执行：

```bash
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 \
  --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" \
  > "$OUT.console.log" 2>&1 &
```

也可执行`bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8`，它会依次检查、冒烟、训练、最终评估；这个命令会开始训练，本轮没有执行。

恢复与重评：

```bash
$PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" \
  --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```

新训练用新输出目录，拒绝覆盖；只从本目录last续训，严格核对源码/数据/GPU/batch身份。硬中断留下锁时先确认旧进程退出，再人工移除该OUT下`.running.lock`。不杀他人进程，不自动解锁或重跑。

回传manifest、metrics、evaluation、best/last、四份预测NPZ、冒烟/测速记录和console日志。Raw和EMA分列，训练期间最高与最终复评分开。

## 验证状态

CPU32项通过（12项新测试＋20项继承回归），包括流形约束、中点、原点有限梯度、线性注意力与独立平方复杂度公式的前后向等价、关闭路径与旧原件逐位一致、两段FFT保留、真实小输入网络反传、严格恢复。

GPU完整10240点冒烟、训练时长、分类准确率均【待验证】，本轮不启动训练。测试报告在`cpu_test_results.json`；代码差异见`changes.diff`。

来源：Hypformer https://arxiv.org/abs/2407.01290 （§4.1—4.3、4.5）。本包独立实现适配算子，没有拷贝其整套训练工程。
