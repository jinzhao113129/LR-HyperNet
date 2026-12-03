# SECNet双曲门控＋Linear SDNA：轻量双分支快测

本轮准备一个组合实验：SECNet启用双曲门控，另一路由既有IMP机制SNN替换为完整Linear SDNA特征骨干。两路从零联合训练，不加载外部预训练或历史68.31%权重。

## 模型与输入

```text
同一条增强后的10240个事件（t,x,y,p）
  ├─ SECNet：原分组、空间/时间傅里叶、各阶段双曲门控
  │          → 原max+mean读出1080维 → LN+Linear → 256维
  └─ 按时间排序、按事件数等分16段 → 正负极性128×128计数网格
             → 完整Linear SDNA → 每步256维 → LN+Linear → 256维
两路每步拼接512维 → Dropout0.5 → Linear101
训练：沿用既有双分支逐步标签平滑CE；评估：16步logits平均
```

- 不启用G16、CSA、全局token、PDSA、额外辅助监督或Muon。
- SECNet骨干及双曲门控来自既有快测快照，`bundle/`的12份文件逐字节保留。
- SDNA复用作者补充包的`model_sdna.py`与`ilif.py`，完整保留stem、降采样、CPE、局部Linear注意力、门控BN和MLP；去掉其独立分类头，输出逐时刻特征。
- SDNA配置：通道128→256，3×3邻域，dilation=3/2，逐通道注意力，整数级数D=4，leaky膜电位、detach soft reset，tau=1.5。
- 实际作者骨干depths=4生成1+2个注意力块，特征骨干1,923,584参数；加101类独立头是1,949,541，接近论文表4的1.95M。论文表1写1+1块，与补充代码不一致：本包明确采用补充代码1+2，不静默裁剪。
- tau=1.5来自论文表6，显式覆盖作者iLIF代码默认2.0。不是从我们的测试集调参。
- 原代码构造时先建立普通LIF再替换为iLIF。依赖适配只把构造LIF改为占位接口，所有占位必须被作者iLIF替换；遗漏就报错。原类和函数AST一致，iLIF文件逐字节一致；不需要timm、SpikingJelly或CuPy。

完整组合共4,003,986参数，SECNet有3个双曲门控。该数是本地构造实算；显存和吞吐尚未实测。

这是SDNA适配到现有轻量双分支的实验，不是复现论文89.65%。事件来自已采样H5，帧划分按事件数，原论文的数据、训练长度和增强均不同。

## 固定快测协议

| 项目 | 设置 |
|---|---|
| 数据 | N-Caltech101百度单窗，train3596/test934，10240×4 |
| 增强 | 原augment3，训练共14384条，两路共享同一增强事件 |
| 训练 | seed42，100轮上限，连续15轮raw无提升早停 |
| 优化 | AdamW lr0.001、wd0.0001、Cosine T_max100，FP32 |
| 批量 | 默认batch8、累积4，有效batch32；4/8/16可提前测 |
| EMA | 0.999，每次optimizer.step后更新，整数buffer直接复制 |
| 损失 | 原双分支16步融合logits平均CE，目标正确类0.8，其余0.2/100 |
| 权重 | best/last，同时保存raw与EMA、优化器、调度器、RNG和早停计数 |
| 最终评估 | 固定seed42及batch，best/last × raw/EMA，934条不丢尾batch |

这是组合效果快测：相对旧IMP双分支同时改变了SNN骨干和SECNet门控，不能把增益单独归因于SDNA或双曲几何。历史Raw68.31/EMA68.74只作参照，仍要核对实际配置和预测。

## 环境与数据

使用现有Linux CUDA PyTorch环境：Python3.10+、PyTorch2.2+、NumPy、h5py。CPU本地使用`D:\Pyhton\python.exe`，PyTorch2.12.0+cpu；该Windows环境不是GPU机器安装包。

本包不含数据、权重或Python环境，不访问网络，也不自动安装依赖。不要使用CIFAR、全量62703/5226或TORE派生数据。

轻量H5的冻结SHA256：

```text
train.h5 a8c52be42dd426b9b31985969922e55f8f26af7a8774d68a7a1fc880c4385495
test.h5  955843abb7e34586baabf894f4a4956351e0cd1ebb4bc29bf29bc6bccd58883f
```

## 操作顺序

下面路径均须替换为实际绝对路径；不依赖任何旧服务器账号或固定GPU。

```bash
cd /实际解压目录/sdna_hgate_dual_quick_20261128
PY=/实际环境/bin/python
DATA=/实际轻量数据目录
OUT=/实际结果目录/sdna_hgate_dual_s42
GPU=0
export PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
$PY -c 'import torch,numpy,h5py; print(torch.__version__,torch.version.cuda,torch.cuda.is_available())'
$PY verify_cpu.py
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
```

预期CPU32项通过；check核对源码、数据SHA与形状。未通过不要跳过检查。

### 先测显存与速度（不训练）

```bash
$PY benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
```

分别启动独立进程测batch4/8/16，每项5次真实10240点前反向；报告峰值显存、吞吐、各分支及3个门控梯度。保留至少10%显存余量，任一卡忙即拒绝使用，不杀进程。

`benchmark.json`给出通过项及最快批量建议。GPU OOM、耗时和显存都尚待实测；失败查看对应`batch*.log`，不得把“未产生结果”算作通过。选定batch后冻结，不能训练中途改；micro-batch不同会影响BN统计。

### 确认后才启动训练

假设选择batch8，直接复用对应冒烟文件：

```bash
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 \
  --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" \
  > "$OUT.console.log" 2>&1 &
```

如果不测速、明确使用默认batch8，可以执行`bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8`，顺序检查、冒烟、训练及最终评估。该脚本会启动训练，本轮仅准备，未执行。

### 中断恢复与重新评估

```bash
$PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" \
  --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```

只能从同目录last续训，数据、源码、GPU身份与batch必须匹配。源码和环境保持不变；原始CPU测试验证下一步参数/EMA恢复逐位一致，但跨CUDA版本不承诺逐位一致。

硬中断可能留下`.running.lock`。先确认旧PID已退出，再手动移除该目录的这一份锁；脚本不擅自清锁或覆盖旧结果。新实验必须使用新OUT目录。

## 回收结果

保存`manifest.json`、`metrics.jsonl`、`evaluation.json`、best/last.pth、四份逐样本预测NPZ、console日志、benchmark日志及冒烟JSON。训练期间最高与固定seed最终复评分开记录；Raw为主要对比，EMA单列。

## 来源与验收边界

- SDNA论文：https://www.mdpi.com/1099-4300/28/10/1130
- 作者补充包：https://www.mdpi.com/article/10.3390/e28101130/s1
- 作者原始文件在`reference/sdna/`，引用和SHA见`references.json`。
- 本包CPU32项通过；真实128网格16步SDNA CPU前向通过；缩小分组的真实双路与3个门控反传通过。
- 完整10240点batch4/8/16 GPU冒烟、运行时长、准确率均【待验证】。不写成已验证有效。
- 不修改生产仓库、旧结果、其他组件包；不提交Git、不更新飞书。
