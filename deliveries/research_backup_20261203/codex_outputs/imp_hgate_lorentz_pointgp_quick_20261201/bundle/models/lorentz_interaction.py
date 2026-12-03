"""借鉴Hypformer HTC/HRC的末阶段替换模块，不是完整Hypformer复现。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def lift(space: torch.Tensor, curvature: torch.Tensor) -> torch.Tensor:
    """空间坐标补齐正time-like坐标，满足Lorentz内积=-1/c。"""
    time = (space.square().sum(-1, keepdim=True) + curvature.reciprocal()).sqrt()
    return torch.cat((time, space), dim=-1)


def tangent_origin(point: torch.Tensor, curvature: torch.Tensor) -> torch.Tensor:
    """稳定的原点log映射，time-like坐标不是事件时间。"""
    space = point[..., 1:]
    length = space.norm(dim=-1, keepdim=True)
    scaled = curvature.sqrt() * length
    ratio = torch.asinh(scaled) / scaled.clamp_min(1e-8)
    ratio = torch.where(scaled < 1e-6, 1 - scaled.square() / 6, ratio)
    return space * ratio


def midpoint(left: torch.Tensor, right: torch.Tensor,
             curvature: torch.Tensor) -> torch.Tensor:
    """等权Lorentz外在中点；不是欧氏残差后仅补一个time-like坐标。"""
    mixed = (left + right) * .5
    # 流形归一化的小差分用float64计算，保留反向到float32参数。
    stable = mixed.double()
    norm = stable[..., :1].square() - stable[..., 1:].square().sum(-1, keepdim=True)
    if (norm.detach() <= 0).any():
        raise FloatingPointError('Lorentz midpoint is not future time-like')
    return (stable / (curvature.double() * norm).sqrt()).to(mixed.dtype)


def focused(space: torch.Tensor) -> torch.Tensor:
    """正值平方核并保持向量范数；p=2、温度1固定，不读取标签。"""
    positive = F.relu(space) + 1e-6
    squared = positive.square()
    return squared * (positive.norm(dim=-1, keepdim=True)
                      / squared.norm(dim=-1, keepdim=True).clamp_min(1e-8))


def linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[B,H,S,D]线性重排，无S×S矩阵，返回相同形状。"""
    products = k.transpose(-1, -2) @ v
    denominator = (q * k.sum(dim=-2, keepdim=True)).sum(-1, keepdim=True)
    return (q @ products) / denominator.clamp_min(1e-8)


class LorentzLinear(nn.Module):
    """固定同曲率HTC：对含time-like的完整坐标做线性，再回到流形。"""

    def __init__(self, incoming: int, outgoing: int):
        """incoming/outgoing只计space-like维度。"""
        super().__init__()
        self.linear = nn.Linear(incoming + 1, outgoing)

    def forward(self, point: torch.Tensor, curvature: torch.Tensor) -> torch.Tensor:
        """[... ,incoming+1]→[... ,outgoing+1]。"""
        return lift(self.linear(point), curvature)


class LorentzInteraction(nn.Module):
    """替换最后阶段全局门控分支，保留傅里叶和局部卷积，不额外堆CSA。"""

    def __init__(self, channels: int, hidden: int = 64, heads: int = 4):
        """固定c=.4，不改变分类损失、不共享其他模块曲率。"""
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden must divide heads')
        self.channels, self.hidden, self.heads = channels, hidden, heads
        self.register_buffer('curvature', torch.tensor(.4))
        self.input_norm = nn.LayerNorm(channels)
        self.input_projection = nn.Linear(channels, hidden)
        self.query = LorentzLinear(hidden, hidden)
        self.key = LorentzLinear(hidden, hidden)
        self.value = LorentzLinear(hidden, hidden)
        self.value_residual = nn.Linear(hidden, hidden)
        self.mix_projection = LorentzLinear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.ff1 = LorentzLinear(hidden, hidden * 2)
        self.ff2 = LorentzLinear(hidden * 2, hidden)
        self.ff_norm = nn.LayerNorm(hidden)
        self.output_projection = nn.Linear(hidden, channels)

    def _heads(self, point: torch.Tensor) -> torch.Tensor:
        """拆分space-like维度，头内不分配跨样本或跨中心索引。"""
        batch, count = point.shape[:2]
        return point[..., 1:].reshape(batch, count, self.heads, -1).transpose(1, 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,S]→[B,C,S]；仅边界进入/离开流形，内部HTC/HRC与中点残差。"""
        with torch.autocast(device_type=features.device.type, enabled=False):
            x = features.transpose(1, 2).float()
            c = self.curvature
            base = lift(.25 * self.input_projection(self.input_norm(x)), c)
            q, k, v = [focused(self._heads(layer(base, c)))
                       for layer in (self.query, self.key, self.value)]
            mixed = linear_attention(q, k, v)
            mixed = mixed.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.hidden)
            value_space = v.transpose(1, 2).reshape_as(mixed)
            attended = self.mix_projection(lift(mixed + self.value_residual(value_space), c), c)
            attended = lift(self.norm(midpoint(base, attended, c)[..., 1:]), c)
            feedforward = lift(F.gelu(self.ff1(attended, c)[..., 1:]), c)
            feedforward = self.ff2(feedforward, c)
            output = lift(self.ff_norm(midpoint(attended, feedforward, c)[..., 1:]), c)
            return self.output_projection(tangent_origin(output, c)).transpose(1, 2).to(features.dtype)
