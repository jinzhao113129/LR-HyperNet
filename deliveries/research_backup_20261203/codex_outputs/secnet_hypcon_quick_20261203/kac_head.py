"""KAC分类头的独立适配；仅使用官方forward实际参与的RBF与线性映射。"""
import torch
from torch import nn


class RBFClassifier(nn.Module):
    """固定16个高斯基，每条输入输出连接学习基函数系数。"""

    def __init__(self, input_dim: int, classes: int):
        """输入为分类器256维隐藏特征，输出样本类别logits。"""
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.register_buffer('grid', torch.linspace(-2, 2, 16))
        self.register_buffer('bandwidth', torch.tensor(4 / 15))
        self.coefficients = nn.Linear(input_dim * 16, classes, bias=False)
        nn.init.zeros_(self.coefficients.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """按官方有效路径：LayerNorm、RBF展开、零初始化系数映射。"""
        z = self.layernorm(x)
        basis = torch.exp(-((z[..., None] - self.grid) / self.bandwidth).square())
        return self.coefficients(basis.flatten(-2))
