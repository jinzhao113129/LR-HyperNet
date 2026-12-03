"""借鉴ECAF-GCN的H→Q、E→K/V，适配SECNet阶段特征；不是原论文复现。"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from local_remote_grouper import poincare_exp_origin, poincare_log_origin


def pairwise_distance(points: torch.Tensor, curvature: torch.Tensor | None) -> torch.Tensor:
    """计算[B,S,S]距离，不构造[B,S,S,D]；None表示欧氏对照。"""
    squared = points.square().sum(-1)
    differences = (squared.unsqueeze(-1) + squared.unsqueeze(-2)
                   - 2 * torch.bmm(points, points.transpose(1, 2))).clamp_min(0)
    if curvature is None:
        return torch.sqrt(differences + 1e-6)
    radial = (1 - curvature * squared).clamp_min(1e-5)
    denominator = radial.unsqueeze(-1) * radial.unsqueeze(-2)
    argument = (1 + 2 * curvature * differences / denominator).clamp_min(1 + 1e-5)
    return torch.acosh(argument) / curvature.sqrt()


class CrossSpaceAttention(nn.Module):
    """几何邻域聚合生成Q，欧氏特征作K/V，输出保持原[B,C,S]形状。"""

    def __init__(self, channels: int, hidden_dim: int = 64, heads: int = 4,
                 neighbors: int = 16, geometry: str = 'hyperbolic',
                 residual_scale: float = .1):
        """输入通道数及瓶颈参数；geometry切换同结构欧氏对照。"""
        super().__init__()
        if geometry not in ('hyperbolic', 'euclidean'):
            raise ValueError('geometry必须为hyperbolic或euclidean')
        if hidden_dim < 1 or heads < 1 or hidden_dim % heads or neighbors < 1:
            raise ValueError('hidden_dim须被heads整除，neighbors为正')
        self.geometry, self.neighbors = geometry, neighbors
        self.input_projection = nn.Linear(channels, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.graph_linear = nn.Linear(hidden_dim, hidden_dim)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, dropout=0., batch_first=True)
        self.output_projection = nn.Linear(hidden_dim, channels)
        self.curvature_raw = nn.Parameter(torch.tensor(math.log(math.expm1(.4))),
                                           requires_grad=geometry == 'hyperbolic')
        self.temperature_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def curvature(self) -> torch.Tensor:
        """正曲率幅值对应负曲率-c，避免abs在零点卡梯度。"""
        return F.softplus(self.curvature_raw) + 1e-4

    def structural_query(self, euclidean: torch.Tensor) -> torch.Tensor:
        """先聚合邻域再生成Q，避免只做exp/log互逆映射的恒等支路。"""
        c = self.curvature() if self.geometry == 'hyperbolic' else None
        tangent = self.graph_linear(euclidean)
        if c is not None:
            points = poincare_exp_origin(tangent, c)
            values = poincare_log_origin(points, c)
        else:
            points, values = tangent, tangent
        size = points.shape[1]
        if size == 1:
            return self.query_norm(F.gelu(values))
        distances = pairwise_distance(points, c)
        diagonal = torch.eye(size, dtype=torch.bool, device=points.device).unsqueeze(0)
        distances = distances.masked_fill(diagonal, float('inf'))
        selected, indices = distances.topk(min(self.neighbors, size - 1), largest=False, sorted=True)
        temperature = F.softplus(self.temperature_raw) + 1e-4
        weights = (-selected / temperature).softmax(-1)
        batch = torch.arange(points.shape[0], device=points.device)[:, None, None]
        neighbors = values[batch, indices]
        aggregated = values + (weights.unsqueeze(-1) * neighbors).sum(-2)
        if c is not None:
            aggregated = poincare_log_origin(poincare_exp_origin(F.gelu(aggregated), c), c)
        else:
            aggregated = F.gelu(aggregated)
        return self.query_norm(aggregated)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """关闭AMP做几何与注意力，保留输入dtype及欧氏残差主路径。"""
        if x.ndim != 3 or x.shape[-1] < 1:
            raise ValueError('输入必须为非空[B,C,S]')
        with torch.autocast(device_type=x.device.type, enabled=False):
            euclidean = .25 * self.input_norm(self.input_projection(x.transpose(1, 2).float()))
            query = self.structural_query(euclidean)
            mixed, _ = self.attention(query, euclidean, euclidean, need_weights=False)
            residual = self.output_projection(mixed).transpose(1, 2)
        return x + self.residual_scale.to(x.dtype) * residual.to(x.dtype)
