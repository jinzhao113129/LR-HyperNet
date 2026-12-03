"""SDNA第一阶段→时空取样→SECNet；独立CPU原型，不含训练入口。"""
from __future__ import annotations

from pathlib import Path
import sys
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'bundle'), str(ROOT / 'bundle/models')]
from sdna_vendor.model_sdna import (PatchEmbedInit, SpikingneighborTransformer,
                                    _swap_lif_to_ilif)
from sdna_vendor.ilif import MultiStepMultiSpikeNode
from sdna_vendor.compat import MultiStepLIFNode, MultiStepParametricLIFNode


def event_layout(points: torch.Tensor, steps: int = 16,
                 size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """输入[B,4,N]，返回[B,N]时间段及[B,2,N]像素xy，保持原事件顺序。"""
    if points.ndim != 3 or points.shape[1] != 4:
        raise ValueError('Expected [B,4,N] in t/x/y/p order')
    if not points.is_floating_point() or not torch.isfinite(points).all():
        raise ValueError('Expected finite floating point events')
    if steps < 1 or size < 8 or size % 8 or points.shape[-1] < steps:
        raise ValueError('Need N>=steps>=1 and size a positive multiple of 8')
    if ((points[:, :3] < 0) | (points[:, :3] > 1)).any():
        raise ValueError('Expected normalized t/x/y in [0,1]')
    if not ((points[:, 3] == -1) | (points[:, 3] == 1)).all():
        raise ValueError('Expected polarity -1/+1')
    batch, _, count = points.shape
    order = points[:, 0].argsort(dim=-1, stable=True)
    segments = torch.empty_like(order)
    sorted_segments = torch.arange(count, device=points.device) * steps // count
    segments.scatter_(1, order, sorted_segments.expand(batch, -1))
    pixels = (points[:, 1:3] * size).long().clamp(0, size - 1)
    return segments, pixels


def aligned_frames(points: torch.Tensor, steps: int = 16, size: int = 128
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """一次生成计数帧与反向映射，避免建帧和回采样使用不同分段规则。"""
    segments, pixels = event_layout(points, steps, size)
    batch = points.shape[0]
    x, y = pixels.unbind(dim=1)
    polarity = (points[:, 3] > 0).long()
    index = ((segments * 2 + polarity) * size + y) * size + x
    flat = points.new_zeros((batch, steps * 2 * size * size))
    flat.scatter_add_(1, index, torch.ones_like(index, dtype=points.dtype))
    frames = flat.view(batch, steps, 2, size, size).transpose(0, 1).contiguous()
    return frames, segments, pixels


def sample_feature_maps(maps: torch.Tensor, segments: torch.Tensor,
                        pixels: torch.Tensor, stride: int = 8) -> torch.Tensor:
    """将[T,B,C,H,W]按时间段和空间格点双线性取回[B,C,N]，边缘复制。"""
    if maps.ndim != 5 or segments.ndim != 2 or pixels.shape != (segments.shape[0], 2, segments.shape[1]):
        raise ValueError('Invalid map or mapping shapes')
    time, batch, channels, height, width = maps.shape
    if batch != segments.shape[0] or segments.dtype != torch.long or stride < 1:
        raise ValueError('Invalid batch, segment dtype or stride')
    if maps.device != segments.device or maps.device != pixels.device:
        raise ValueError('Mapping and feature maps must share device')
    if (segments < 0).any() or (segments >= time).any() or (pixels < 0).any():
        raise ValueError('Mapping index outside range')
    coords = pixels.to(maps.dtype) / stride
    x = coords[:, 0].clamp(0, width - 1)
    y = coords[:, 1].clamp(0, height - 1)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=width - 1), (y0 + 1).clamp(max=height - 1)
    dx, dy = x - x0, y - y0
    flat = maps.permute(1, 0, 3, 4, 2).reshape(batch, -1, channels)
    output = maps.new_zeros((batch, segments.shape[1], channels))
    for xx, yy, weight in ((x0, y0, (1-dx)*(1-dy)), (x1, y0, dx*(1-dy)),
                            (x0, y1, (1-dx)*dy), (x1, y1, dx*dy)):
        index = (segments * height + yy) * width + xx
        output = output + flat.gather(1, index[..., None].expand(-1, -1, channels)) * weight[..., None]
    return output.transpose(1, 2).contiguous()


class SDNAPointStem(nn.Module):
    """作者SDNA的patch_embed1+stage1，替换SECNet原始点嵌入。"""

    def __init__(self, output_channels: int = 64, tiny: bool = False) -> None:
        """正式网格128、16步、前端128通道；tiny仅用于CPU接口验证。"""
        super().__init__()
        self.size = 16 if tiny else 128
        self.steps = 16
        width = 32 if tiny else 128
        self.front = nn.Sequential(
            PatchEmbedInit(self.size, self.size, 2, width),
            SpikingneighborTransformer(dim=width, num_heads=16, neighborhood_size=(3, 3),
                dilation=3, n_groups=None, pos_mode='cpe', op_mode='local_sdsa', mlp_ratio=1))
        _swap_lif_to_ilif(self.front, D=4, membrane=True, leaky=True)
        for module in self.front.modules():
            if isinstance(module, (MultiStepLIFNode, MultiStepParametricLIFNode)):
                raise RuntimeError('Unreplaced placeholder LIF')
            if isinstance(module, MultiStepMultiSpikeNode):
                module.tau = 1.5
        self.projection = nn.Sequential(nn.Conv1d(width, output_channels, 1, bias=False),
                                        nn.BatchNorm1d(output_channels), nn.GELU())

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """建帧→脉冲前端→按原事件顺序回采样，返回原点嵌入形状。"""
        frames, segments, pixels = aligned_frames(points, self.steps, self.size)
        maps = self.front(frames)
        features = sample_feature_maps(maps, segments, pixels)
        return self.projection(features)


def make_serial_model(tiny: bool = False, hgate: bool = False) -> nn.Module:
    """返回单骨干单分类头；prototype默认只替换stem，不叠双曲门控变量。"""
    from FECNet import FECNet
    kwargs = dict(use_hyperbolic_gate=hgate, global_readout='off')
    if tiny:
        kwargs['group_number'] = [96, 48, 24, 12]
    model = FECNet(num_classes=101, **kwargs)
    model.embed_dim = SDNAPointStem(model.feature_list[0], tiny=tiny)
    return model
