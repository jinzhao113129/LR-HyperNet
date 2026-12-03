"""PEConv启发的差分池化，复用特征邻域，不复现空间KNN。"""
import torch
from torch import nn


class EdgePool(nn.Module):
    """原始邻居特征减FPS中心，先max再MLP，输出下一阶段通道。"""

    def __init__(self, inputs: int, outputs: int):
        """输入C，输出2C+4，与现有TFA接口一致。"""
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(inputs, outputs), nn.GELU(),
                                 nn.Linear(outputs, outputs))

    def forward(self, neighbors, centers):
        """输入[B,S,K,C]和[B,S,C]，返回[B,S,D]。"""
        if neighbors.ndim != 4 or centers.shape != neighbors.shape[:2] + neighbors.shape[-1:]:
            raise ValueError('邻居与中心形状不匹配')
        return self.mlp((neighbors - centers.unsqueeze(-2)).amax(-2))


def enable_edge_pool(model):
    """移除SFA与AGG参数后注册替代块；TFA与后续路径保持不变。"""
    model.edge_pool_blocks = nn.ModuleList([
        EdgePool(model.feature_list[i], model.feature_list[i + 1])
        for i in range(model.stages)])
    model.fft_sptaial_list = nn.ModuleList()
    model.fft_sptaial_weight_list = nn.ParameterList()
    model.aggregation_list = nn.ModuleList()
    for grouper in model.local_grouper_list:
        grouper.track_edge_pool = True
    return model
