"""第五批单路适配：双曲角度分类、双向特征归一化、合取MIL读出。"""
from __future__ import annotations

import math
import torch
from torch import nn


def exterior_angle_cosine(prototypes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """单位Poincare球外角余弦；逐样本逐原型计算，不混合batch距离。"""
    p2 = prototypes.square().sum(-1)[None]
    x2 = points.square().sum(-1)[:, None]
    dot = points @ prototypes.T
    distance = (points[:, None] - prototypes[None]).square().sum(-1).clamp_min(1e-12)
    numerator = dot * (1 + p2) - p2 * (1 + x2)
    denominator = (p2 * distance * (1 + p2 * x2 - 2 * dot).clamp_min(1e-12)).sqrt()
    return (numerator / denominator.clamp_min(1e-12)).clamp(-1 + 1e-6, 1 - 1e-6)


class HyperbolicAngularHead(nn.Module):
    """HPEC外角启发的CE分类头，不使用原文hinge损失或外部语义原型。"""

    def __init__(self, features: int, classes: int, dimensions: int = 128):
        """构造101类等半径正则单纯形，切空间参数保持普通AdamW兼容。"""
        super().__init__()
        if dimensions < classes:
            raise ValueError('当前正则单纯形实现要求维数不少于类别数')
        self.projection = nn.Linear(features, dimensions)
        simplex = torch.eye(classes) - torch.ones(classes, classes) / classes
        simplex = torch.nn.functional.pad(simplex, (0, dimensions - classes))
        simplex = torch.nn.functional.normalize(simplex, dim=-1) * math.tanh(.3)
        self.register_buffer('prototypes', simplex)
        self.register_buffer('temperature', torch.tensor(.1))
        self.register_buffer('curvature', torch.tensor(1.))
        self.dimensions = dimensions

    def ball_features(self, features: torch.Tensor) -> torch.Tensor:
        """切空间半径平滑映射到[.4,1)，避免硬截断导致半径停止学习。"""
        tangent = self.projection(features) / math.sqrt(self.dimensions)
        norm = tangent.norm(dim=-1, keepdim=True)
        bounded = .4 + .6 * norm.tanh()
        return tangent / norm.clamp_min(1e-6) * bounded.tanh()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,256]→[B,101]；用角度余弦作logit，沿用原平滑CE。"""
        points = self.ball_features(features)
        self.last_radius = points.detach().norm(dim=-1).mean()
        return exterior_angle_cosine(self.prototypes, points) / self.temperature


class FeatureDualNorm(nn.Module):
    """PointNorm的局部均值/全局标准差双向归一化，仅作用学习特征。"""

    def __init__(self, channels: int):
        """两次仿射分别作用邻居和锚点，不把t/x/y当作物体表面坐标。"""
        super().__init__()
        self.neighbor_scale = nn.Parameter(torch.ones(1, 1, 1, channels))
        self.neighbor_bias = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.anchor_scale = nn.Parameter(torch.ones(1, 1, channels))
        self.anchor_bias = nn.Parameter(torch.zeros(1, 1, channels))

    def forward(self, neighbors: torch.Tensor, anchors: torch.Tensor):
        """[B,S,K,D]与[B,S,D]→同形；std按每条样本独立计算。"""
        batch = neighbors.shape[0]
        delta = neighbors - anchors.unsqueeze(2)
        scale = delta.reshape(batch, -1).std(-1, keepdim=True).reshape(batch, 1, 1, 1)
        normalized = delta / (scale + 1e-5)
        normalized = normalized * self.neighbor_scale + self.neighbor_bias
        reverse = anchors.unsqueeze(2) - normalized.mean(2, keepdim=True)
        reverse_scale = reverse.reshape(batch, -1).std(-1, keepdim=True).reshape(batch, 1, 1, 1)
        transformed = (reverse / (reverse_scale + 1e-5)).squeeze(2)
        transformed = transformed * self.anchor_scale + self.anchor_bias
        self.last_forward_scale = scale.detach().mean()
        self.last_reverse_scale = reverse_scale.detach().mean()
        return normalized, transformed


class DualNormGrouper(nn.Module):
    """复用原FPS/KNN/组内排序，只替换最后阶段学习特征的归一化。"""

    def __init__(self, original: nn.Module):
        """原grouper返回未归一化拼接，坐标仍执行原center标准化。"""
        super().__init__()
        if original.normalize != 'center':
            raise ValueError('此冻结适配仅支持原center归一化')
        self.base = original
        self.base.normalize = None
        channels = original.affine_alpha.shape[-1] - 4
        self.normalizer = FeatureDualNorm(channels)
        self.channels = channels

    def forward(self, coordinates: torch.Tensor, features: torch.Tensor):
        """原分组执行一次；学习特征与4维坐标采用分离的归一化路径。"""
        new_coordinates, raw = self.base(coordinates, features)
        channels = self.channels
        grouped = raw[..., :channels + 4]
        anchors = raw[:, :, 0, channels + 4:]
        neighbors, anchors = self.normalizer(grouped[..., :channels], anchors)
        centered = grouped - grouped.mean(2, keepdim=True)
        batch = len(grouped)
        scale = centered.reshape(batch, -1).std(-1, keepdim=True).reshape(batch, 1, 1, 1)
        spatial = centered[..., channels:] / (scale + 1e-5)
        return new_coordinates, torch.cat((neighbors, spatial,
            anchors.unsqueeze(2).expand(-1, -1, raw.shape[2], -1)), dim=-1)


class ConjunctiveMIL(nn.Module):
    """PointMIL合取读出：先逐点非线性分类，再由注意力加权平均证据。"""

    def __init__(self, channels: int, classes: int, hidden: int = 128):
        """无位置编码、额外KNN或逐点标签，不加载作者权重。"""
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh(),
                                       nn.Linear(hidden, 1), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Linear(channels, channels // 2),
            nn.ReLU(), nn.Dropout(.5), nn.Linear(channels // 2, classes))

    def evidence(self, features: torch.Tensor):
        """返回点权重和点类别证据，用于独立公式校验与解释。"""
        attention = self.attention(features)
        logits = self.classifier(features)
        return attention, logits

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,N,C]→[B,classes]；均值而非除以权重之和。"""
        attention, logits = self.evidence(features)
        self.last_attention = attention.detach().mean()
        return (attention * logits).mean(dim=1)


def install_component(model: nn.Module, variant: str) -> nn.Module:
    """独立安装一个组件，隔离随机初始化，默认关闭逐位保留。"""
    if variant == 'off':
        return model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(291203)
        if variant == 'hypangle':
            original = model.classifier[-1]
            model.classifier[-1] = HyperbolicAngularHead(original.in_features, original.out_features)
        elif variant == 'dualnorm':
            model.local_grouper_list[-1] = DualNormGrouper(model.local_grouper_list[-1])
        elif variant == 'pointmil':
            model.global_readout_mode = 'pointmil'
            model.global_readout = ConjunctiveMIL(model.feature_list[-1], model.classifier[-1].out_features)
            model.classifier = nn.Identity()
        else:
            raise ValueError('Unknown fifth-batch component: ' + variant)
    return model


def component_diagnostics(model: nn.Module) -> dict:
    """只读取上次前向的脱离计算图标量，不额外前向或改随机流。"""
    values = {}
    for name, module in model.named_modules():
        if isinstance(module, HyperbolicAngularHead):
            values[name] = dict(mean_ball_radius=float(getattr(module, 'last_radius', 0)),
                curvature=float(module.curvature), temperature=float(module.temperature))
        elif isinstance(module, FeatureDualNorm):
            values[name] = dict(forward_std=float(getattr(module, 'last_forward_scale', 0)),
                reverse_std=float(getattr(module, 'last_reverse_scale', 0)))
        elif isinstance(module, ConjunctiveMIL):
            values[name] = dict(mean_point_weight=float(getattr(module, 'last_attention', 0)))
    return values
