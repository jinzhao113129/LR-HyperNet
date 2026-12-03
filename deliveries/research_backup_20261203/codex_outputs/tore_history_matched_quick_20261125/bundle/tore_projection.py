"""不改变SECNet几何输入的近期历史投影。"""
from __future__ import annotations

import torch
from torch import nn


class HistoryProjection(nn.Module):
    """将6维年龄及6维mask投影到原输入嵌入通道。"""

    def __init__(self, channels: int) -> None:
        """固定32维瓶颈，小幅初始化输出层，避免大幅扰动输入特征。"""
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(12, 32, 1, bias=False), nn.GELU(),
                                    nn.Conv1d(32, channels, 1, bias=False))
        nn.init.normal_(self.layers[-1].weight, mean=0.0, std=1e-3)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """返回[B,C,N]；缺失历史用mask清零年龄，保留mask本身。"""
        if history.ndim != 3 or history.shape[1] != 12:
            raise ValueError('历史必须为[B,12,N]')
        ages, mask = history[:, :6], history[:, 6:]
        return self.layers(torch.cat([ages * mask, mask], dim=1))
