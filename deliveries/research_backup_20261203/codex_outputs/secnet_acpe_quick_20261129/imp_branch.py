"""IMP-SNN机制的纯Torch双分支适配，不声称复现原文成绩。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def event_frames(points: torch.Tensor, steps: int = 16, size: int = 128) -> torch.Tensor:
    """将[B,4,N]归一化t/x/y/p按事件数分16段，计数到正负极性128网格。"""
    if points.ndim != 3 or points.shape[1] != 4 or not torch.isfinite(points).all():
        raise ValueError('Expected finite [B,4,N] in t,x,y,p order')
    if (points[:, :3] < -1e-6).any() or (points[:, :3] > 1 + 1e-6).any():
        raise ValueError('t/x/y must use the project normalized [0,1] representation')
    if not torch.all((points[:, 3] == -1) | (points[:, 3] == 1)):
        raise ValueError('Expected polarity -1/+1; do not guess another encoding')
    batch, _, count = points.shape
    if count < steps:
        raise ValueError('Each temporal segment needs at least one event')
    order = points[:, 0].argsort(dim=1, stable=True)
    events = points.gather(2, order[:, None].expand(-1, 4, -1))
    temporal = torch.arange(count, device=points.device) * steps // count
    x = (events[:, 1] * size).long().clamp(0, size - 1)
    y = (events[:, 2] * size).long().clamp(0, size - 1)
    polarity = (events[:, 3] > 0).long()
    index = ((temporal[None] * 2 + polarity) * size + y) * size + x
    frames = points.new_zeros(batch, steps * 2 * size * size)
    frames.scatter_add_(1, index, torch.ones_like(index, dtype=points.dtype))
    return frames.view(batch, steps, 2, size, size).transpose(0, 1).contiguous()


class Spike(torch.autograd.Function):
    """硬脉冲前向，Sigmoid(alpha=4)替代梯度反向。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        """保存膜电位并产生0/1脉冲。"""
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor]:
        """以Sigmoid导数近似不可微阈值。"""
        (x,) = ctx.saved_tensors
        sigmoid = (4 * x).sigmoid()
        return (grad * 4 * sigmoid * (1 - sigmoid),)


class InitialPotentialLIF(nn.Module):
    """每个C/H/W位置学习初始膜电位；每次调用重新初始化，无跨batch状态。"""

    def __init__(self, channels: int, size: int):
        """预注册全部参数，避免首轮前向才生成参数被优化器遗漏。"""
        super().__init__()
        self.initial = nn.Parameter(torch.empty(1, channels, size, size).uniform_(.4, .6))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """tau=2、输入衰减、soft reset、detach reset，返回[T,B,C,H,W]。"""
        voltage = self.initial.expand_as(sequence[0])
        spikes = []
        for current in sequence.unbind(0):
            voltage = voltage + (current - voltage) / 2
            spike = Spike.apply(voltage - 1)
            voltage = voltage - spike.detach()
            spikes.append(spike)
        return torch.stack(spikes)


class ConvSpike(nn.Module):
    """时间维共享卷积与BatchNorm，随后有状态时间递推。"""

    def __init__(self, cin: int, cout: int, size: int):
        """创建卷积、BN和显式注册的初始膜电位。"""
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.bn = nn.BatchNorm2d(cout)
        self.neuron = InitialPotentialLIF(cout, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """BN统计合并T/B，与多步SpikingJelly层的布局相同。"""
        time, batch = x.shape[:2]
        x = self.bn(self.conv(x.flatten(0, 1)))
        return self.neuron(x.view(time, batch, *x.shape[1:]))


class IMPFeatures(nn.Module):
    """原配置[1,1,2,4]、[64,128,256,512]层级，输出逐时刻512维特征。"""

    def __init__(self, size: int = 128, widths=(64, 128, 256, 512)):
        """空间网格128是本项目适配选择，不视作原论文输入协议。"""
        super().__init__()
        layers, cin = [], 2
        for stage, (width, depth) in enumerate(zip(widths, (1, 1, 2, 4))):
            for _ in range(depth):
                layers.append(ConvSpike(cin, width, size))
                cin = width
            if stage < 3:
                layers.append(TemporalPool())
                size //= 2
        self.layers = nn.Sequential(*layers)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """返回[T,B,C]，池化仅作用于空间轴。"""
        return self.layers(frames).mean(dim=(-2, -1))


class TemporalPool(nn.Module):
    """保持时间与样本隔离的2×2平均池化。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入/输出均为[T,B,C,H,W]。"""
        time, batch = x.shape[:2]
        out = F.avg_pool2d(x.flatten(0, 1), 2)
        return out.view(time, batch, *out.shape[1:])


class DualBranch(nn.Module):
    """SECNet事件点与IMP机制SNN同时训练，归一化投影后拼接。"""

    def __init__(self, secnet: nn.Module, sec_dim: int = 1080, classes: int = 101,
                 size: int = 128, widths=(64, 128, 256, 512)):
        """拿掉SECNet末端分类头，保留原max+mean特征读出。"""
        super().__init__()
        self.secnet = secnet
        self.secnet.classifier = nn.Identity()
        self.snn = IMPFeatures(size, widths)
        self.sec_project = nn.Sequential(nn.LayerNorm(sec_dim), nn.Linear(sec_dim, 256))
        self.snn_project = nn.Sequential(nn.LayerNorm(widths[-1]), nn.Linear(widths[-1], 256))
        self.fusion_head = nn.Sequential(nn.Dropout(.5), nn.Linear(512, classes))
        self.size = size
        self.temporal_logits = None

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """训练保留16步融合logits用于平滑TET；推理输出时间均值logits。"""
        sec = self.sec_project(self.secnet(points))
        temporal = self.snn_project(self.snn(event_frames(points, size=self.size)))
        features = torch.cat((sec.unsqueeze(0).expand(16, -1, -1), temporal), dim=-1)
        self.temporal_logits = self.fusion_head(features)
        return self.temporal_logits.mean(0)
