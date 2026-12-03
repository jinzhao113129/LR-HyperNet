# f-LIF分数阶充电适配：独立轻量快测

本包在原SECNet＋IMP双分支上只改一个研究因素，从零训练；不加载现存68.95%权重，不修改在跑任务。三个新包分别测，不叠加。是否有效待实际训练确认。

## 方法与改动位置
替换原IMP分支8个神经元的充电递推，保留原可学习初始膜电位、tau=2、阈值1、Sigmoid替代梯度和detach软重置。
固定α=0.5、步长h=1，完整保留16段历史，不截断、不detach历史、不搜索α。
采用显式Caputo-L1增量充电：
`a_k=(k+1)^(1−α)−k^(1−α)`；
`u_n=v_(n−1)+Γ(2−α)(I_n−v_(n−1))/2−Σ_(k=1)^(n−1) a_k Δv_(n−k)`；
`s_n=H(u_n−1), v_n=u_n−stopgrad(s_n), Δv_n=v_n−v_(n−1)`。
v_0仍是IMP初值。α=1时历史权重全部为0，严格恢复原tau2递推。
这是“分数阶充电＋IMP局部重置”的混合适配，历史保存重置后的状态；不是官方spikeDE的整网耦合求解器，也不是逐行复现其GL模块。官方源码仅供溯源，运行无需torchfde或spikeDE。
独立系数形式的L1数值参考、阶数1退化、因果与完整历史梯度均有CPU测试。原文的提点不能直接套到本适配。

SECNet骨干、事件数16段、正负极性128网格、SNN层数/宽度、投影/拼接融合头、逐时间步平滑CE、测试时间均值logits均不变。
先完整构造旧模型，再接新模块；新模块初始化在独立保存恢复的Torch随机上下文中进行，共享参数初值和构造后的随机状态都与原IMP一致。

## 原文依据与来源
Fractional-order Spiking Neural Network，ICLR 2026。原文Table 7中相同CNN/128通道设置，N-Caltech101为66.82→70.26%；原文8:2划分、128网格、16步，不能和本地轻量数据直接比。
https://arxiv.org/html/2507.16937

`reference/sources.json`记录官方仓库commit；`reference/`是冻结原文件，不能把参考源码当作本包运行实现。TDM和DS-MPA测试直接与官方函数比较前向，DS-MPA还比较输入梯度。f-LIF依据上述明确公式独立测试，不宣称与官方整网数值相同。

## 数据、配置与环境
- 复用已经交付的百度单窗H5：train3596/test934，每条10240×4；增强3后14384条训练样本。
- batch8/累积4，有效batch32；100轮、patience15、seed42、AdamW lr0.001/wd0.0001、Cosine、EMA0.999。
- 标签平滑沿用本地定义：真类0.8、其余各0.2/(101−1)，不换Torch的另一种定义。
- **必须匹配原IMP实际micro-batch**。若原IMP是batch4，这里也用batch4/累积8；不能跨micro-batch直接报组件提升。包支持4/8/16但不自动挑batch。
- Python3.10+、CUDA版Torch2.2+、numpy、h5py，复用原IMP可运行环境；不需要编译扩展，不需要联网下载依赖或权重。
- 包不含数据、环境和checkpoint。`expected_data.json`记录H5 SHA，启动会校验。

## 解压后启动
将下列路径换成当前机器的实际绝对路径。`GPU`是获准使用的物理卡号；一包只占一张卡，卡忙退出，不kill、不自动转用其他卡。
```bash
cd /实际解压位置/imp_fractional_quick_20261128
PY=/实际虚拟环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际日志目录/fractional_s42
GPU=0
$PY -m unittest discover -p 'test*.py' -v
mkdir -p "$(dirname "$OUT")"
nohup bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8 > "$OUT.console.log" 2>&1 &
```
OUT必须是新目录。start.sh先check，再用真实10240点和指定batch做5步前向/反向、AdamW与EMA更新，通过后才训练。验收检查有限loss/梯度、SECNet/SNN/融合头都有梯度；TDM/DS-MPA另检查新增参数有非零梯度，峰值reserved须保留至少10%显存。
**本地仅CPU，真实GPU冒烟未运行**。完整16步f-LIF历史会增加显存和耗时，DS-MPA也有额外成本；不承诺原batch一定放得下。OOM时停止，不自动降配或启动其他任务；与原IMP统一micro-batch后再登记新实验。

## 中断恢复与评估
保存best/last raw、EMA、AdamW、Cosine、早停计数和Python/NumPy/CPU/CUDA随机状态。只在epoch边界恢复；半轮中断从上个已保存epoch重新开始，不声称逐batch恢复。
```bash
CUDA_VISIBLE_DEVICES="$GPU" "$PY" run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.smoke.json" --resume "$OUT/last.pth"
```
恢复前先确认旧进程已退出；异常遗留锁需人工核实后处理。源码/数据/GPU身份/batch不同拒绝恢复。
训练结束自动固定eval seed42，对best/last各评估raw与EMA，保存4份逐样本NPZ（标签、mark、logits、预测、batch、seed）和evaluation.json。比较时使用同协议IMP的对应复评结果，不拿训练最高68.95%直接相减。

## 回收文件与待验收项
回收manifest.json、metrics.jsonl、evaluation.json、四份预测、best/last.pth及OUT.smoke.json。CPU日志是cpu_test.log，结果是cpu_test_results.json。
GPU显存、吞吐、真实训练稳定性和准确率全部待验收。暂不更新飞书，不提交git。新增参数量在preparation_stats.json；不把参数量或CPU测试当作提点证据。
