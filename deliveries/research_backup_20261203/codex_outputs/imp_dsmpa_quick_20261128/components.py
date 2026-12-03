"""IMP双分支的三个独立适配：TDM、Caputo-L1充电、DS-MPA。"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from imp_branch import ConvSpike, Spike


class TemporalDifference(nn.Module):
    """沿真实16段时间轴作逐通道一阶调制，初始严格恒等。"""

    def __init__(self, channels: int):
        """输入通道数决定零初始化的可学习系数。"""
        super().__init__()
        self.coefficient = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入[T,B,C,H,W]；首步历史补零，每条记录独立。"""
        previous = torch.cat((torch.zeros_like(x[:1]), x[:-1]), dim=0)
        coefficient = self.coefficient.view(1, 1, -1, 1, 1)
        return (1 + coefficient) * x - coefficient * previous


class FractionalInitialLIF(nn.Module):
    """显式Caputo-L1充电加IMP局部软重置；不是官方整网求解器复现。"""

    def __init__(self, original: nn.Module, alpha: float = .5):
        """复用原初始膜电位；冻结阶数，保留完整16步历史与梯度。"""
        super().__init__()
        if not 0 < alpha <= 1:
            raise ValueError('alpha must be in (0,1]')
        self.initial = original.initial
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float64))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """非零初值L1增量公式；alpha=1严格恢复tau2 IMP递推。"""
        alpha = float(self.alpha)
        voltage = self.initial.expand_as(sequence[0])
        increments, spikes = [], []
        scale = math.gamma(2 - alpha)
        for index, current in enumerate(sequence.unbind(0)):
            memory = torch.zeros_like(voltage)
            for lag in range(1, index + 1):
                weight = (lag + 1) ** (1 - alpha) - lag ** (1 - alpha)
                memory = memory + weight * increments[index - lag]
            charged = voltage + scale * ((current - voltage) / 2) - memory
            spike = Spike.apply(charged - 1)
            updated = charged - spike.detach()
            increments.append(updated - voltage)
            voltage = updated
            spikes.append(spike)
        return torch.stack(spikes)


def lif_states(node: nn.Module, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """原IMP递推并返回重置前膜电位；脉冲和梯度路径保持原定义。"""
    voltage = node.initial.expand_as(sequence[0])
    spikes, potentials = [], []
    for current in sequence.unbind(0):
        voltage = voltage + (current - voltage) / 2
        potentials.append(voltage)
        spike = Spike.apply(voltage - 1)
        voltage = voltage - spike.detach()
        spikes.append(spike)
    return torch.stack(spikes), torch.stack(potentials)


def convolution_current(layer: ConvSpike, x: torch.Tensor) -> torch.Tensor:
    """只计算原卷积和合并T/B的BN，布局不变。"""
    time, batch = x.shape[:2]
    current = layer.bn(layer.conv(x.flatten(0, 1)))
    return current.view(time, batch, *current.shape[1:])


class MembraneAttention(nn.Module):
    """按冻结RIPE官方DSMPA公式，仅转换时间布局为[T,B,C,H,W]。"""

    def __init__(self, channels: int):
        """保留三路无偏置投影和初值为1的逐通道gamma。"""
        super().__init__()
        self.W_Q = nn.Conv2d(channels, channels, 1, bias=False)
        self.W_K = nn.Conv2d(channels, channels, 1, bias=False)
        self.W_V = nn.Conv2d(channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.ones(1, 1, channels, 1, 1))

    def forward(self, membrane: torch.Tensor, previous: torch.Tensor,
                current: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Q/K读当前膜电位，V读前一步脉冲；不构造N×N注意力。"""
        if membrane.shape != previous.shape or membrane.shape != current.shape:
            raise ValueError('DS-MPA requires identical membrane/spike/current shapes')
        time, batch, channels, height, width = current.shape
        potentials = membrane.flatten(0, 1)
        spikes = previous.flatten(0, 1)
        query = F.elu(self.W_Q(potentials).flatten(2).transpose(1, 2)) + 1
        key = F.elu(self.W_K(potentials).flatten(2).transpose(1, 2)) + 1
        value = self.W_V(spikes).flatten(2).transpose(1, 2)
        numerator = query @ (key.transpose(1, 2) @ value)
        denominator = (query * key.sum(1, keepdim=True)).sum(-1, keepdim=True)
        attention = (numerator / (denominator + 1e-5)).transpose(1, 2)
        attention = attention.reshape(time, batch, channels, height, width)
        return current + self.gamma * attention * current, attention


class ComponentFeatures(nn.Module):
    """在原IMP层对象上接入一个因素，保留SECNet和融合头的初始化。"""

    def __init__(self, original: nn.Module, variant: str, alpha: float = .5):
        """TDM覆盖8个卷积；f-LIF替换8个神经元；DS-MPA覆盖3个同宽层对。"""
        super().__init__()
        if variant not in ('tdm', 'fractional', 'dsmpa'):
            raise ValueError('Unknown component: ' + variant)
        self.layers = original.layers
        self.variant = variant
        self.tdm = nn.ModuleDict()
        self.attentions = nn.ModuleDict()
        self.pair_sources: set[int] = set()
        previous_used = -1
        for index, layer in enumerate(self.layers):
            if not isinstance(layer, ConvSpike):
                continue
            if variant == 'tdm':
                self.tdm[str(index)] = TemporalDifference(layer.conv.in_channels)
            if variant == 'fractional':
                layer.neuron = FractionalInitialLIF(layer.neuron, alpha)
            if variant == 'dsmpa' and index > previous_used + 1 and index > 0:
                previous = self.layers[index - 1]
                if isinstance(previous, ConvSpike) and previous.conv.out_channels == layer.conv.out_channels:
                    self.attentions[str(index)] = MembraneAttention(layer.conv.out_channels)
                    self.pair_sources.add(index - 1)
                    previous_used = index

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """保持时间和样本隔离；膜电位只在一次调用内短暂保存。"""
        x = frames
        membrane = previous_spikes = None
        for index, layer in enumerate(self.layers):
            key = str(index)
            if key in self.tdm:
                x = self.tdm[key](x)
            if index in self.pair_sources:
                x, membrane = lif_states(layer.neuron, convolution_current(layer, x))
                previous_spikes = torch.cat((torch.zeros_like(x[:1]), x[:-1]), dim=0)
            elif key in self.attentions:
                current = convolution_current(layer, x)
                current, _ = self.attentions[key](membrane, previous_spikes, current)
                x = layer.neuron(current)
                membrane = previous_spikes = None
            else:
                x = layer(x)
        return x.mean(dim=(-2, -1))


def configure(model: nn.Module, variant: str) -> nn.Module:
    """原模型构造完成后接入，避免新模块随机数改变骨干共享初始化。"""
    model.snn = ComponentFeatures(model.snn, variant)
    return model
