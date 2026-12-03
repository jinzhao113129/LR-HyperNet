"""沿用已测试PointGP事件几何适配，不改原单组件公式。"""
import torch
from torch import nn
from torch.nn import functional as F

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
