"""第三批单路SECNet：图平滑、几何聚合、门控卷积，各自独立安装。"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from graph_smoothing import graph_smoothing_knn


class SmoothedGrouper(nn.Module):
    """沿用原FPS、归一化和特征KNN度量，仅最后stage平滑图连接。"""

    def __init__(self, base: nn.Module):
        """搬入原注册状态，state_dict键不增加base前缀。"""
        super().__init__()
        self.__dict__.update(base.__dict__)

    def forward(self, xytp: torch.Tensor, points: torch.Tensor):
        """返回原尺寸中心与分组，平滑索引重新按原输入位置排序。"""
        from modules import index_points, square_distance, furthest_point_sample
        b, _, _ = xytp.shape
        if self.use_scale_norm_fps:
            xytp = (xytp - xytp.mean(1, keepdim=True)) / (xytp.std(1, keepdim=True) + 1e-5)
        else:
            xytp = self.fps_parameter * xytp
        xytp = xytp.contiguous()
        fps_idx = furthest_point_sample(xytp[..., :3], self.groups).long().sort(1).values
        new_points = index_points(points, fps_idx)
        with torch.no_grad():
            distance = square_distance(points.detach(), points.detach())
            all_idx = graph_smoothing_knn(distance, self.kneighbors, steps=3,
                                         max_candidates=4 * self.kneighbors, alpha=.5)
            idx = index_points(all_idx, fps_idx).sort(-1).values
            self.last_unique_fraction = ((idx[..., 1:] != idx[..., :-1]).sum(-1) + 1).float().mean() / self.kneighbors
        grouped_xytp = index_points(xytp, idx)
        new_xytp = grouped_xytp.mean(2)
        grouped = torch.cat([index_points(points, idx), grouped_xytp], -1)
        if self.normalize is not None:
            if self.normalize == 'center':
                mean = grouped.mean(2, keepdim=True)
            else:
                mean = (torch.cat([new_points, new_xytp], -1) if self.use_xyz else new_points).unsqueeze(-2)
            std = (grouped - mean).reshape(b, -1).std(-1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
            grouped = (grouped - mean) / (std + 1e-5)
        anchor = new_points.unsqueeze(2).expand(-1, -1, self.kneighbors, -1)
        return new_xytp, torch.cat([grouped, anchor], -1)


class GeometryAggregation(nn.Module):
    """受PointGP式13–23启发的事件组内向量权重，非完整PointGP。"""
    returns_features = True
    needs_geometry = True

    def __init__(self, channels: int):
        """dt、dx/dy分开编码；不把t当物体表面的第三个空间轴。"""
        super().__init__()
        hidden = 32
        self.offset = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)
        self.space = nn.Linear(4, hidden)
        self.time = nn.Linear(2, hidden)
        self.context = nn.Linear(hidden, hidden)
        self.fuse = nn.Linear(2 * hidden, channels)
        self.value = nn.Linear(channels, channels, bias=False)
        self.position_space = nn.Linear(2, channels, bias=False)
        self.position_time = nn.Linear(1, channels, bias=False)
        self.norm = nn.LayerNorm(channels)

    def forward(self, features: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        """[BS,K,C]与对应归一化t/x/y/p→[BS,C]；几何每次显式传入。"""
        relative = geometry[..., :3] - geometry[..., :3].mean(1, keepdim=True)
        offset = self.offset(features - features.mean(1, keepdim=True))
        corrected = relative + offset
        spatial = torch.cat([relative[..., 1:3], corrected[..., 1:3]], -1)
        temporal = torch.cat([relative[..., :1], corrected[..., :1]], -1)
        local = F.gelu(self.space(spatial) + self.time(temporal))
        context = F.gelu(self.context(local)).amax(1, keepdim=True).expand_as(local)
        weights = self.fuse(torch.cat([local, context], -1)).softmax(1)
        values = self.value(features) + self.position_space(relative[..., 1:3]) + self.position_time(relative[..., :1])
        self.last_entropy = -(weights.detach() * weights.detach().clamp_min(1e-12).log()).sum(1).mean()
        return self.norm((weights * values).sum(1)) + features.mean(1)


class GatedConvBlock(nn.Module):
    """MambaOut GatedCNN的1D迁移，沿原中心索引卷积，不引入SSM。"""

    def __init__(self, channels: int):
        """缩小扩张比控制参数，二维7×7改为一维7，均是显式适配。"""
        super().__init__()
        self.hidden = math.ceil(channels / 3)
        self.conv_channels = max(1, self.hidden // 2)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.fc1 = nn.Linear(channels, 2 * self.hidden)
        self.conv = nn.Conv1d(self.conv_channels, self.conv_channels, 7, padding=3,
                              groups=self.conv_channels)
        self.fc2 = nn.Linear(self.hidden, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,S]→同形；保留原中心顺序，不声称该顺序严格因果。"""
        original = features.transpose(1, 2)
        g, direct, conv = self.fc1(self.norm(original)).split(
            (self.hidden, self.hidden - self.conv_channels, self.conv_channels), dim=-1)
        conv = self.conv(conv.transpose(1, 2)).transpose(1, 2)
        gate = F.gelu(g)
        self.last_gate_magnitude = gate.detach().abs().mean()
        return (original + self.fc2(gate * torch.cat([direct, conv], -1))).transpose(1, 2)


def install_component(model: nn.Module, variant: str) -> nn.Module:
    """先构造相同旧基线，再独立安装一种组件；不扰动主随机流。"""
    if variant == 'off':
        return model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(291129)
        if variant == 'graphsmooth':
            model.local_grouper_list[-1] = SmoothedGrouper(model.local_grouper_list[-1])
        elif variant == 'geoprime':
            model.aggregation_list[-1] = GeometryAggregation(model.feature_list[-1])
        elif variant == 'gatedconv':
            model.conv_list[-1] = GatedConvBlock(model.feature_list[-1])
        else:
            raise ValueError('Unknown third-batch component')
    return model


def component_diagnostics(model: nn.Module) -> dict:
    """只读最近batch诊断，不额外前向或改随机状态。"""
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, SmoothedGrouper):
            result[name] = dict(unique_neighbor_fraction=float(getattr(module, 'last_unique_fraction', 0)))
        elif isinstance(module, GeometryAggregation):
            result[name] = dict(neighbor_entropy=float(getattr(module, 'last_entropy', 0)))
        elif isinstance(module, GatedConvBlock):
            result[name] = dict(gate_magnitude=float(getattr(module, 'last_gate_magnitude', 0)))
    return result
