# SDNA前端与SECNet串接原型

日期：2026年11月28日。当前是**CPU接口原型，不是可启动训练的快测包**。没有训练入口、预训练权重或数据集，不能拿它替换现有双分支任务直接续训。

## 实际结构

```text
[B,4,10240]事件，t/x/y/p
 → 按时间稳定排序、按事件数分16段，正负极性计数网格128×128
 → SDNA patch_embed1 + stage1：每步128通道、16×16网格
 → 用每个原事件的时间段和xy，从对应空间特征图双线性取样
 → 128→64点特征投影
 → SECNet原分组、邻居汇总、两段傅里叶与普通门控
 → 一套max+mean及101类分类头
```

它替换SECNet的`embed_dim`，没有完整SDNA第二阶段，没有第二套分类头，也没有末端特征拼接。保留原x/y/t/p给分组器，点坐标不会被网格特征覆盖。

本原型默认不开双曲门控，先验证“串接接口”本身。代码保留显式`hgate=True`构造能力，但本轮未测试这个组合，不作为已验收配置。正式快测是否沿用双曲门控，应在冻结实验方案时写明，不能混用两种结果。

## 前端与桥接定义

- 直接使用既有冻结包中的作者SDNA `PatchEmbedInit`和一个`SpikingneighborTransformer`，不运行patch_embed2/stage2。
- 前端使用local_sdsa、CPE、dilation=3、iLIF D=4、tau=1.5，膜电位只在当前forward的16步内递推。这里不是完整SDNA复现。
- 同一次`aligned_frames`计算同时生成计数帧和逆映射。时间相同的事件保持输入相对顺序；当点数不整除16时，使用`floor(rank*16/N)`，与已有双分支建帧逐位一致。
- xy先按原建帧规则量化到128网格。三次stride2池化后，粗网格位置u对应输入格点8u；以`pixel/8`双线性采样，超过最后粗格点时使用边缘值。
- 这种取样是**粗时空上下文回填**，不是无损恢复事件原始特征。池化和分段已丢失部分信息，同像素同时间段的事件可能取到相同特征。原坐标仍由后续分组使用。
- 计数建帧及索引是离散操作，不向事件坐标求可学习采样梯度；分类损失可以通过桥接回到前端卷积及脉冲替代梯度。
- 按事件数分段及窗口内BN不提供逐事件严格因果保证。训练模式BN也会耦合batch统计；状态隔离不等于训练时不同batch组合的输出必须一致。

## 已完成检查

`cpu_results.json`：**14项通过，0失败、0错误**。

1. 与旧建帧逐位一致、总计数守恒；时间并列、不整除分段和原事件顺序恢复。
2. 极性、边界像素、非法值拒绝；带时间/样本/通道标记的空间斜坡独立对齐检查。
3. 回采样对特征图的double精度gradcheck。
4. eval模式A→B→A输出逐位一致；batch与逐样本eval输出在数值容差内一致。
5. 真实小输入串接网络前后向，SNN首层卷积、桥接及分类头均有有限非零梯度。
6. 严格模型重载加相同FPS种子后输出逐位一致；参数在优化器构建前完整注册。
7. 同随机种子下，非stem的SECNet参数/缓冲与基础模型逐位一致；两段FFT模块均保留。
8. 正式尺寸128网格、16步、10240点的**前端CPU前向**通过；完整SECNet只做小输入CPU验证。

完整原型2,137,241参数，其中替换前端211,840。尚未做真实数据准确率、完整10240点网络GPU反传、吞吐、峰值显存和优化器断点续训验证。这些数字不是性能提升证据。

## 本地复跑

环境沿用Python、Torch、NumPy等现有依赖；不新装timm、SpikingJelly或CuPy。作者多步神经元已使用既有包的兼容方式替换，未改作者算子源码。

```powershell
cd 'D:\UserData\Desktop\学习\进组\codex_outputs\sdna_secnet_serial_prototype_20261128'
& 'D:\Pyhton\python.exe' verify_cpu.py
```

Linux环境用对应Python执行`python verify_cpu.py`即可检查CPU原型；本轮未在Linux执行。

最小调用：

```python
from serial_model import make_serial_model
model = make_serial_model(tiny=False, hgate=False)
# logits = model(events)  # events: float32 [B,4,N]，归一化t/x/y，p为±1
```

`tiny=True`只用于接口测试：16网格、32通道前端和较少中心，不是正式训练配置。

## 来源与边界

复制来源为`../sdna_hgate_dual_quick_20261128/`，文件SHA保存在`copied_source_identity.json`。`sdna_vendor`及原作者参考文件均原样复制；本轮新增逻辑只在`serial_model.py`，未改旧包或主线仓库。

来源论文与原始下载记录见`references.json`和`reference/sdna/`。串接及点图桥接是本项目适配，不称为CVPR混合检测模型或完整SDNA复现，不使用外部预训练。

下一步应审查粗网格信息损失、前端截取位置和显存，再决定正式快测配置。不要因为CPU测试通过就自动开始训练。
