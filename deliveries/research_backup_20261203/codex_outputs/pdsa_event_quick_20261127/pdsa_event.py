"""四象限跨阶段结构残差；PDSA启发适配，非原版复现。"""
import torch
from torch import nn
from descriptor import quadrant_descriptor


def gather(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """按同一batch中的索引收集特征，不混入其他样本。"""
    batch = torch.arange(values.shape[0], device=values.device)
    batch = batch.view(-1, *([1] * (indices.ndim - 1))).expand_as(indices)
    return values[batch, indices]


class StructureCorrection(nn.Module):
    """将当前空间分布与前阶段描述符差异转成小权重组内残差。"""

    def __init__(self, channels: int, radius: float = .25):
        """radius固定为空间归一化坐标0.25，不使用时间或FPS缩放坐标。"""
        super().__init__()
        self.radius = radius
        self.mapping = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, channels))

    def forward(self, grouped, xy, previous, indices):
        """输出修正特征、原空间组中心、递推描述符；无持久样本缓存。"""
        neighbors = gather(xy, indices)
        center = neighbors.mean(-2)
        offset = neighbors - center.unsqueeze(-2)
        local = quadrant_descriptor(offset, self.radius) / indices.shape[-1]
        old = gather(previous, indices)
        propagated = old.mean(-2)
        delta = old - propagated.unsqueeze(-2)
        descriptor = torch.cat((local, propagated), -1)
        encoded = torch.cat((local.unsqueeze(-2).expand_as(old), delta, old), -1)
        corrected = grouped + .1 * self.mapping(encoded)
        return corrected, center, .5 * (descriptor[..., :4] + descriptor[..., 4:])


def enable_pdsa(model):
    """仅在新模型构造后追加模块；关闭时不注册模块或消费随机数。"""
    model.pdsa_blocks = nn.ModuleList([
        StructureCorrection(g.affine_alpha.shape[-1] + g.affine_alpha.shape[-1] - 4)
        for g in model.local_grouper_list])
    for grouper in model.local_grouper_list:
        grouper.track_pdsa_indices = True
    return model
