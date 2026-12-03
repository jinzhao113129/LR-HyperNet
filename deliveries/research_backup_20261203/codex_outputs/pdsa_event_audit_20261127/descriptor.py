"""PDSA启发的二维空间描述符原型；不包含跨阶段传播或完整PDSA。"""
import torch


def quadrant_descriptor(offset_xy: torch.Tensor, radius: float) -> torch.Tensor:
    """将[...,K,2]相对空间坐标按四象限固定槽位累积，输出[...,4]。

    时间与极性不参与空间距离。中心点和半径外点贡献为零。
    """
    if radius <= 0 or offset_xy.ndim < 2 or offset_xy.shape[-1] != 2:
        raise ValueError('需要正radius及[...,K,2]空间坐标')
    if not torch.isfinite(offset_xy).all():
        raise ValueError('空间坐标有非有限值')
    distance = offset_xy.norm(dim=-1)
    weights = (1 - distance / radius).clamp(min=0)
    weights = weights * (distance > 0)
    index = (offset_xy[..., 0] < 0).long() * 2 + (offset_xy[..., 1] < 0).long()
    out = weights.new_zeros(*weights.shape[:-1], 4)
    return out.scatter_add(-1, index, weights)
