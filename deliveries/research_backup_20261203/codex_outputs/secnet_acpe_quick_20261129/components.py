"""第二批单路SECNet组件：ECE、纯Torch ACPE及AttenFeed。"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def quantized_coordinates(points: torch.Tensor, grid: tuple = (32, 32, 16)) -> torch.Tensor:
    """原t/x/y/p→[B,N,3]整数x/y/t，仅供邻接，不修改原坐标。"""
    if points.ndim != 3 or points.shape[1] != 4 or points.shape[2] == 0:
        raise ValueError('Expected nonempty [B,4,N] events')
    if not torch.isfinite(points).all() or (points[:, :3] < 0).any() or (points[:, :3] > 1).any():
        raise ValueError('Finite normalized t/x/y are required')
    scale = points.new_tensor(grid)
    xyz = points[:, [1, 2, 0]].transpose(1, 2)
    return torch.minimum((xyz * scale).floor().long(), scale.long() - 1)


def event_order(points: torch.Tensor) -> torch.Tensor:
    """固定Morton顺序，同格以时间/x/y/极性规范化，返回每样本索引。"""
    coord = quantized_coordinates(points)
    code = torch.zeros_like(coord[..., 0])
    for bit in range(5):
        for axis in range(3):
            code |= ((coord[..., axis] >> bit) & 1) << (3 * bit + axis)
    order = torch.arange(points.shape[2], device=points.device).expand(points.shape[0], -1)
    for channel in (3, 2, 1, 0):
        values = points[:, channel].gather(1, order)
        order = order.gather(1, values.argsort(dim=1, stable=True))
    return order.gather(1, code.gather(1, order).argsort(dim=1, stable=True))


def reliability_features(xyt: torch.Tensor, xyp: torch.Tensor) -> torch.Tensor:
    """作者ECE公式：非负相邻dt、二值极性乘积、指数连续性。"""
    t, p = xyt[:, 2:3], xyp[:, 2:3]
    dt = torch.cat((torch.zeros_like(t[..., :1]), t[..., 1:] - t[..., :-1]), -1).clamp_min(0)
    normalized = dt / dt.mean(-1, keepdim=True).clamp_min(1e-6)
    previous = torch.cat((torch.zeros_like(p[..., :1]), p[..., :-1]), -1)
    return torch.cat((normalized, p * previous, torch.exp(-normalized).clamp(0, 1)), 1)


class EventCoordinateEmbedding(nn.Module):
    """PointEvent三分支ECE的固定长度适配，输出恢复到原事件索引。"""

    def __init__(self, channels: int = 64, dropout: float = .1):
        """保留作者核宽、3C融合和门控残差，BN沿用作者调用端设置。"""
        super().__init__()
        self.stem_xyz = nn.Sequential(nn.Conv1d(3, channels, 3, padding=1, bias=False), nn.GELU())
        self.stem_xyp = nn.Sequential(nn.Conv1d(3, channels, 3, padding=1, bias=False), nn.GELU())
        self.stem_rel = nn.Sequential(nn.Conv1d(3, channels, 3, padding=1, bias=False), nn.GELU())
        self.stem_final = nn.Sequential(nn.Conv1d(3 * channels, channels, 3, padding=1, bias=False),
                                        nn.BatchNorm1d(channels, eps=1e-3, momentum=.01), nn.GELU())
        self.fuse_gate = nn.Sequential(nn.Conv1d(3 * channels, channels, 1), nn.Sigmoid())
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """[B,4,N]→[B,C,N]，量化只产生顺序，不合并或丢弃事件。"""
        if not ((points[:, 3] == -1) | (points[:, 3] == 1)).all():
            raise ValueError('ECE requires signed polarity -1/+1')
        order = event_order(points)
        ordered = points.gather(2, order[:, None].expand(-1, 4, -1))
        xyt = ordered[:, [1, 2, 0]]
        xyp = torch.cat((ordered[:, 1:3], (ordered[:, 3:4] + 1) / 2), 1)
        rel = reliability_features(xyt, xyp)
        geometry = self.stem_xyz(xyt)
        joined = torch.cat((geometry, self.stem_xyp(xyp), self.stem_rel(rel)), 1)
        gate = self.fuse_gate(joined)
        output = self.drop(geometry + gate * self.stem_final(joined))
        self.last_gate_mean = gate.detach().mean()
        self.last_zero_dt_fraction = (rel[:, 0].detach() == 0).float().mean()
        inverse = order.argsort(1)
        return output.gather(2, inverse[:, None].expand(-1, output.shape[1], -1))


def cell_keys(coords: torch.Tensor, grid: tuple) -> torch.Tensor:
    """[U,4]的batch/x/y/t→无碰撞整型键，轴宽独立定义。"""
    gx, gy, gt = grid
    return ((coords[:, 0] * gx + coords[:, 1]) * gy + coords[:, 2]) * gt + coords[:, 3]


def coalesce_cells(features: torch.Tensor, points: torch.Tensor,
                   grid: tuple = (32, 32, 16)) -> tuple:
    """同格均值、原点逆索引和占用单元坐标；样本ID参与键编码。"""
    b, c, n = features.shape
    if points.shape != (b, 4, n):
        raise ValueError('Features and raw event points are not aligned')
    xyz = quantized_coordinates(points, grid)
    batch = torch.arange(b, device=points.device)[:, None, None].expand(b, n, 1)
    coords = torch.cat((batch, xyz), -1).reshape(-1, 4)
    keys, inverse, counts = torch.unique(cell_keys(coords, grid), sorted=True,
                                         return_inverse=True, return_counts=True)
    packed = features.transpose(1, 2).reshape(-1, c)
    merged = packed.new_zeros(keys.shape[0], c).index_add(0, inverse, packed)
    merged = merged / counts[:, None].to(merged.dtype)
    gx, gy, gt = grid
    t = keys % gt; q = keys // gt
    y = q % gy; q = q // gy
    x = q % gx; ids = q // gx
    return merged, torch.stack((ids, x, y, t), 1), keys, inverse


class OccupiedCellConvolution(nn.Module):
    """占用点上的SubMConv数学算子，无spconv依赖，不生成空单元。"""

    def __init__(self, channels: int, kind: str, grid: tuple = (32, 32, 16)):
        """空间3×3×1或时间1×1×5，每核完整C→C映射。"""
        super().__init__()
        if kind == 'spatial':
            offsets = [(0, x, y, 0) for x in (-1, 0, 1) for y in (-1, 0, 1)]
        elif kind == 'temporal':
            offsets = [(0, 0, 0, t) for t in (-2, -1, 0, 1, 2)]
        else:
            raise ValueError('Unknown anisotropic kernel')
        self.grid = grid
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.long))
        self.weight = nn.Parameter(torch.empty(len(offsets), channels, channels))
        self.bias = nn.Parameter(torch.empty(channels))
        bound = 1 / math.sqrt(len(offsets) * channels)
        nn.init.uniform_(self.weight, -bound, bound); nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features: torch.Tensor, coords: torch.Tensor,
                keys: torch.Tensor) -> torch.Tensor:
        """仅查同样本有效邻接，邻居缺失贡献零，偏置只加一次。"""
        output = self.bias[None].expand(features.shape[0], -1)
        limits = coords.new_tensor(self.grid)
        for i in range(self.offsets.shape[0]):
            query = coords + self.offsets[i]
            valid = ((query[:, 1:] >= 0) & (query[:, 1:] < limits)).all(1)
            wanted = cell_keys(query, self.grid)
            where = torch.searchsorted(keys, wanted).clamp_max(keys.shape[0] - 1)
            found = valid & (keys[where] == wanted)
            neighbor = features[where] * found[:, None].to(features.dtype)
            output = output + F.linear(neighbor, self.weight[i])
        return output


class AnisotropicPointEncoding(nn.Module):
    """ACPE启发的点特征修正，内部量化查邻接，原N个点和残差保留。"""

    def __init__(self, channels: int, grid: tuple = (32, 32, 16)):
        """空间/时间两核、逐通道softmax、线性投影与LN。"""
        super().__init__()
        self.grid = grid
        self.spatial_conv = OccupiedCellConvolution(channels, 'spatial', grid)
        self.temporal_conv = OccupiedCellConvolution(channels, 'temporal', grid)
        self.gate = nn.Sequential(nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, 2 * channels))
        self.proj = nn.Sequential(nn.Linear(channels, channels, bias=False), nn.LayerNorm(channels))

    def forward(self, features: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """[B,C,N]→同形，重复格只在卷积输入均值化，返回逐事件残差。"""
        b, c, n = features.shape
        merged, coords, keys, inverse = coalesce_cells(features, points, self.grid)
        spatial = self.spatial_conv(merged, coords, keys)[inverse]
        temporal = self.temporal_conv(merged, coords, keys)[inverse]
        original = features.transpose(1, 2).reshape(-1, c)
        gates = self.gate(original).reshape(-1, 2, c).softmax(1)
        mixed = gates[:, 0] * spatial + gates[:, 1] * temporal
        output = original + self.proj(mixed)
        self.last_cell_ratio = features.new_tensor(merged.shape[0] / (b * n))
        self.last_spatial_gate = gates[:, 0].detach().mean()
        return output.reshape(b, n, c).transpose(1, 2)


class ACPEEmbedding(nn.Module):
    """保留旧逐点嵌入后接一个ACPE，原点坐标不变。"""

    def __init__(self, base: nn.Module, channels: int):
        """提前注册所有新参数，避免优化器漏收。"""
        super().__init__()
        self.base = base
        self.encoder = AnisotropicPointEncoding(channels)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """调用原输入嵌入，再用原坐标构建局部结构。"""
        return self.encoder(self.base(points), points)


class AttenFeed(nn.Module):
    """论文式4的V投影后GELU注意力，适配末阶段local MLP位置。"""

    def __init__(self, channels: int, heads: int = 4, hidden: int | None = None):
        """隐维默认约C/4，四投影的参数接近原C/2双线性层。"""
        super().__init__()
        self.heads = heads
        self.hidden = hidden or heads * math.ceil(channels / (4 * heads))
        if self.hidden % heads:
            raise ValueError('Hidden dimension must divide heads')
        self.norm = nn.LayerNorm(channels)
        self.q_proj = nn.Linear(channels, self.hidden, bias=False)
        self.k_proj = nn.Linear(channels, self.hidden, bias=False)
        self.v_proj = nn.Linear(channels, self.hidden, bias=False)
        self.out_proj = nn.Linear(self.hidden, channels, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,S]→同形，GELU在V上，不在softmax分数或加权结果上。"""
        x = features.transpose(1, 2)
        b, s, _ = x.shape
        normalized = self.norm(x)
        def split(value: torch.Tensor) -> torch.Tensor:
            """按head分拆；保留中心轴以作注意力。"""
            return value.reshape(b, s, self.heads, self.hidden // self.heads).transpose(1, 2)
        q, k = split(self.q_proj(normalized)), split(self.k_proj(normalized))
        v = split(F.gelu(self.v_proj(normalized)))
        weight = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
        context = (weight @ v).transpose(1, 2).reshape(b, s, self.hidden)
        self.last_entropy = -(weight.detach() * weight.detach().clamp_min(1e-12).log()).sum(-1).mean()
        return F.gelu(x + self.out_proj(context)).transpose(1, 2)


def install_component(model: nn.Module, variant: str) -> nn.Module:
    """完整旧基线先构造；只安装指定单组件，初始化不扰动主CPU RNG。"""
    if variant == 'off':
        return model
    if variant not in ('ece', 'acpe', 'attenfeed'):
        raise ValueError('Unknown second-batch component')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(291042)
        if variant == 'ece':
            model.embed_dim = EventCoordinateEmbedding(model.feature_list[0])
        elif variant == 'acpe':
            model.embed_dim = ACPEEmbedding(model.embed_dim, model.feature_list[0])
        else:
            model.conv_list[-1] = AttenFeed(model.feature_list[-1])
    return model


def component_diagnostics(model: nn.Module) -> dict:
    """读取最近batch诊断，不额外前向或改变随机状态。"""
    report = {}
    for name, module in model.named_modules():
        if isinstance(module, EventCoordinateEmbedding):
            report[name] = dict(gate_mean=float(getattr(module, 'last_gate_mean', 0)),
                                zero_dt_fraction=float(getattr(module, 'last_zero_dt_fraction', 0)))
        elif isinstance(module, AnisotropicPointEncoding):
            report[name] = dict(occupied_cell_ratio=float(getattr(module, 'last_cell_ratio', 0)),
                                spatial_gate=float(getattr(module, 'last_spatial_gate', 0)))
        elif isinstance(module, AttenFeed):
            report[name] = dict(attention_entropy=float(getattr(module, 'last_entropy', 0)), hidden=module.hidden)
    return report
