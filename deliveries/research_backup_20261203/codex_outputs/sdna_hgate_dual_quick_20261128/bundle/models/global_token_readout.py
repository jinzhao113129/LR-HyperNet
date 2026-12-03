"""受AGCN启发的简化尾部读出，不复现图消息传递。"""
import math
import torch
from torch import nn

class GlobalTokenReadout(nn.Module):
    """输入[B,S,C]，单token汇总后投影为[B,2C]，保持原分类头。"""
    def __init__(self, channels: int, mode: str = 'attention'):
        """两模式共享参数结构，仅权重计算不同。"""
        super().__init__()
        if mode not in ('attention','mean') or channels < 1:
            raise ValueError('invalid readout configuration')
        self.channels, self.mode = channels, mode
        self.token = nn.Parameter(torch.empty(1,1,channels))
        nn.init.normal_(self.token, std=.02)
        self.value = nn.Linear(channels, channels)
        self.output = nn.Linear(channels, 2*channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """token为Q、原特征为K、线性特征为V；均值模式使用均匀权重。"""
        if x.ndim != 3 or x.shape[-1] != self.channels or x.shape[1] < 1:
            raise ValueError('expected nonempty [B,S,C]')
        query = self.token.expand(x.shape[0],-1,-1)
        if self.mode == 'attention':
            score = torch.bmm(query, x.transpose(1,2))/math.sqrt(self.channels)
            weights = score.softmax(dim=-1)
        else:
            weights = x.new_full((x.shape[0],1,x.shape[1]),1/x.shape[1])
        pooled = torch.bmm(weights, self.value(x)) + query
        return self.output(pooled[:,0])
