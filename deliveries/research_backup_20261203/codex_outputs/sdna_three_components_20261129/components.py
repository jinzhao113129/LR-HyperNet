"""SDNA独立组件适配：DTA、论文FF-LiDiff及分块STAtten。"""
from __future__ import annotations

import copy
import torch
from torch import nn


class TemporalCrossAttention(nn.Module):
    """作者T-XA的通道可配置版本；输入输出[B,T,C,H,W]。"""

    def __init__(self, steps: int, channels: int):
        """保持作者核宽3/6、same填充和两个可学习尺度。"""
        super().__init__()
        self.conv_t = nn.Conv1d(steps, steps, 3, padding='same', bias=False)
        self.conv_c = nn.Conv1d(channels, channels, 6, padding='same', bias=False)
        self.scale_t = nn.Parameter(torch.tensor(1.0))
        self.scale_c = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """空间均值后交叉处理T/C，按作者加法和乘法回填。"""
        pooled = x.mean((-2, -1))
        temporal = self.conv_t(pooled).sigmoid() * self.scale_t
        channel = self.conv_c(pooled.transpose(1, 2)).transpose(1, 2)
        channel = channel.sigmoid() * self.scale_c
        return (x + temporal[..., None, None]) * (x + channel[..., None, None])


class TemporalChannelAttention(nn.Module):
    """作者TCA：局部深度卷积与全局通道权重共同调制。"""

    def __init__(self, dim: int):
        """对应原kernel_size=7/dilation=3，不改变作者归约宽度算法。"""
        super().__init__()
        self.LTCA = nn.Sequential(
            nn.Conv2d(dim, dim, 5, padding=2, groups=dim),
            nn.Conv2d(dim, dim, 1, groups=dim, dilation=3),
            nn.Conv2d(dim, dim, 1))
        reduction = max(dim // 16, 4)
        self.MLP_block = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False), nn.ReLU(True),
            nn.Linear(dim // reduction, dim, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入[B,TC,H,W]，返回同尺寸调制特征。"""
        global_weight = self.MLP_block(x.mean((-2, -1)))[..., None, None]
        return global_weight * self.LTCA(x) * x


class NonidenticalAttention(nn.Module):
    """作者T-NA的编码、TCA、解码和残差。"""

    def __init__(self, dim: int):
        """创建完整TC通道映射，不用低秩或分组近似冒充原模块。"""
        super().__init__()
        self.encoding = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.GELU())
        self.tca = TemporalChannelAttention(dim)
        self.decoding = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入输出[B,TC,H,W]；保留原残差。"""
        return self.decoding(self.tca(self.encoding(x))) + x


class DualTemporalAttention(nn.Module):
    """DTA核心，显式接收调制信号x和被调制输出spikes。"""

    def __init__(self, channels: int, steps: int = 16):
        """从作者固定C=64改为传入C；其余按公开算子保留。"""
        super().__init__()
        self.steps, self.channels = steps, channels
        self.T_XA = TemporalCrossAttention(steps, channels)
        self.T_NA = NonidenticalAttention(steps * channels)

    def forward(self, x: torch.Tensor, spikes: torch.Tensor) -> torch.Tensor:
        """[T,B,C,H,W]双输入→同形输出，不跨调用缓存。"""
        if x.shape != spikes.shape or x.ndim != 5:
            raise ValueError('DTA needs two identical [T,B,C,H,W] shapes')
        t, b, c, h, w = x.shape
        if (t, c) != (self.steps, self.channels):
            raise ValueError('DTA T/C differ from frozen configuration')
        signal = x.transpose(0, 1).contiguous()
        tna = self.T_NA(signal.reshape(b, t * c, h, w)).reshape(b, t, c, h, w)
        weight = (tna * self.T_XA(signal)).sigmoid().transpose(0, 1)
        return spikes * weight


class DTAAttention(nn.Module):
    """在第一阶段SSA输出处重标定；输入为SSA前特征，不称原突触定位复现。"""

    def __init__(self, base: nn.Module):
        """保留原SSA全部算子，仅添加一个DTA块。"""
        super().__init__()
        self.base = base
        self.component = DualTemporalAttention(base.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """原SSA输出作为被调制信号，x作为权重构建信号。"""
        return self.component(x, self.base(x))


def inhibitory_score(q: torch.Tensor, heads: int) -> torch.Tensor:
    """按每头通道分两半，返回兴奋和减抑制和[T,B,heads,N]。"""
    t, b, c, n = q.shape
    if c % (2 * heads):
        raise ValueError('Each head must have even channel count')
    q = q.reshape(t, b, heads, c // heads, n)
    half = q.shape[3] // 2
    return q[:, :, :, :half].sum(3) - q[:, :, :, half:].sum(3)


class FFLiDiffAttention(nn.Module):
    """按SpiLiFormer论文式4–8替换第一阶段SSA，保留SDNA的iLIF。"""

    def __init__(self, base: nn.Module, heads: int = 8):
        """复用Q/K和输出投影；移除不再使用的V及C通道gate BN。"""
        super().__init__()
        self.base, self.heads = base, heads
        if base.dim % (2 * heads):
            raise ValueError('FF-LiDiff channel/head mismatch')
        del self.base.v_conv, self.base.v_bn, self.base.v_lif
        self.base.gate_bn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """两半Query经原iLIF后相减生成mask，不增加反馈前向或损失。"""
        t, b, c, h, w = x.shape
        flat = x.flatten(3).flatten(0, 1)
        q = self.base.q_lif(self.base.q_bn(self.base.q_conv(flat)).reshape(t, b, c, -1))
        k = self.base.k_lif(self.base.k_bn(self.base.k_conv(flat)).reshape(t, b, c, -1))
        mask = self.base.att_lif(inhibitory_score(q, self.heads))
        context = (mask.unsqueeze(3) * k.reshape(t, b, self.heads, c // self.heads, -1))
        context = context.reshape(t * b, c, -1)
        out = self.base.proj_bn(self.base.proj_conv(context)).reshape(t, b, c, h, w)
        return self.base.proj_lif(out)


def block_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    heads: int = 8, block: int = 4) -> torch.Tensor:
    """[T,B,C,N]→[T,B,C,N]，Q(KᵀV)/(block*N)，无TN平方矩阵。"""
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4:
        raise ValueError('QKV require matching [T,B,C,N]')
    t, b, c, n = q.shape
    if t % block or c % heads or block < 1:
        raise ValueError('Block/time or head/channel mismatch')
    def packed(x: torch.Tensor) -> torch.Tensor:
        """按时间块拼接空间token，样本和头维保持分离。"""
        return x.reshape(t // block, block, b, heads, c // heads, n).permute(
            0, 2, 3, 1, 5, 4).reshape(t // block, b, heads, block * n, c // heads)
    out = packed(q) @ (packed(k).transpose(-1, -2) @ packed(v)) / (block * n)
    return out.reshape(t // block, b, heads, block, n, c // heads).permute(
        0, 3, 1, 2, 5, 4).reshape(t, b, c, n)


class STAttention(nn.Module):
    """替换末阶段最后一个SSA为四步全空间分块注意力。"""

    def __init__(self, base: nn.Module, heads: int = 8, block: int = 4):
        """保持原QKV、iLIF、gate BN和输出投影，改变交互范围。"""
        super().__init__()
        self.base, self.heads, self.block = base, heads, block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """沿整段16步运行神经元；注意力仅在四步块内交互。"""
        t, b, c, h, w = x.shape
        flat = x.flatten(3).flatten(0, 1)
        values = [getattr(self.base, name + '_lif')(
            getattr(self.base, name + '_bn')(getattr(self.base, name + '_conv')(flat))
            .reshape(t, b, c, -1)) for name in ('q', 'k', 'v')]
        context = self.base._gate(block_attention(*values, heads=self.heads, block=self.block))
        out = self.base.proj_bn(self.base.proj_conv(context.flatten(0, 1)))
        return self.base.proj_lif(out.reshape(t, b, c, h, w))


def install_component(model: nn.Module, variant: str) -> nn.Module:
    """完整基线先构造，再在独立RNG上下文安装单个组件；off原样返回。"""
    if variant == 'off':
        return model
    if variant not in ('dta', 'fflidiff', 'statten'):
        raise ValueError('Unknown component: ' + variant)
    block = model.snn.stage2[-1] if variant == 'statten' else model.snn.stage1[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(290042)
        cls = dict(dta=DTAAttention, fflidiff=FFLiDiffAttention, statten=STAttention)[variant]
        block.ssa = cls(block.ssa)
    return model
