"""HypCD启发的双视图距离监督对比；仅损失算子，不加载原文预训练。"""
import torch
from torch import nn


class HyperbolicSupCon(nn.Module):
    """输入[B,2,D]，每条记录第二视图始终提供一个有效正样本。"""

    def __init__(self, curvature: float = .1, temperature: float = .1):
        """曲率和温度固定为buffer，禁止随AdamW变化。"""
        super().__init__()
        self.register_buffer('curvature', torch.tensor(curvature))
        self.register_buffer('temperature', torch.tensor(temperature))

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """原点exp映射后用负双曲距离构造监督对比log概率。"""
        if features.ndim != 3 or features.shape[1] != 2:
            raise ValueError('require exactly two views [B,2,D]')
        b, _, d = features.shape
        if b < 2:
            return features.sum() * 0
        z = features.transpose(0, 1).reshape(2*b, d) / d**.5
        n = z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        c = self.curvature
        z = torch.tanh(c.sqrt()*n) * z / (c.sqrt()*n)
        # 通过asinh形式避免acosh(1)及近零距离的不稳定梯度。
        sq = (z[:,None]-z[None,:]).square().sum(-1)
        radius = (1-c*z.square().sum(-1)).clamp_min(1e-6)
        dist = 2/c.sqrt() * torch.asinh((c*sq/(radius[:,None]*radius[None,:])).clamp_min(1e-12).sqrt())
        logits = -dist / self.temperature
        diagonal = torch.eye(2*b, dtype=torch.bool, device=z.device)
        targets = labels.repeat(2)
        positive = targets[:,None].eq(targets[None,:]) & ~diagonal
        logp = logits - logits.masked_fill(diagonal, -torch.inf).logsumexp(-1,keepdim=True)
        return -((logp * positive).sum(-1) / positive.sum(-1).clamp_min(1)).mean()
