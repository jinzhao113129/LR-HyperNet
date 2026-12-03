"""单路SECNet组件：差分邻域聚合、局部Derf和自适应谱滤波。"""
from __future__ import annotations

import math
import torch
from torch import nn


class DynamicErf(nn.Module):
    """Derf式10的一维通道布局，替换指定局部BN，不读取batch统计。"""

    def __init__(self, channels: int):
        """初始化alpha=.5、shift=0、逐通道weight=1/bias=0。"""
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([.5]))
        self.shift = nn.Parameter(torch.tensor([0.]))
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B,C,S]→同形，独立映射每个元素。"""
        if x.ndim != 3 or x.shape[1] != self.weight.numel():
            raise ValueError('Derf expects [B,C,S] with configured C')
        bounded = torch.erf(self.alpha * x + self.shift)
        self.last_saturation = (bounded.detach().abs() > .99).float().mean()
        return bounded * self.weight[None, :, None] + self.bias[None, :, None]


class DifferentialNeighborPool(nn.Module):
    """DIFF启发的单查询局部聚合；不称完整Differential Transformer复现。"""

    returns_features = True

    def __init__(self, channels: int, head_dim: int = 32, depth: int = 2):
        """两对QK、共享原邻居V、可学习lambda及RMS仿射。"""
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(channels, 2 * head_dim, bias=False)
        self.k_proj = nn.Linear(channels, 2 * head_dim, bias=False)
        self.lambda_q1 = nn.Parameter(torch.randn(head_dim) * .1)
        self.lambda_k1 = nn.Parameter(torch.randn(head_dim) * .1)
        self.lambda_q2 = nn.Parameter(torch.randn(head_dim) * .1)
        self.lambda_k2 = nn.Parameter(torch.randn(head_dim) * .1)
        self.lambda_init = .8 - .6 * math.exp(-.3 * depth)
        self.rms_weight = nn.Parameter(torch.ones(channels))

    def weights(self, x: torch.Tensor) -> torch.Tensor:
        """组均值构造查询；softmax差允许负权重，不作第二次softmax。"""
        q = self.q_proj(x.mean(1)).reshape(x.shape[0], 2, self.head_dim)
        k = self.k_proj(x).reshape(x.shape[0], x.shape[1], 2, self.head_dim)
        scores = torch.einsum('bhd,bnhd->bhn', q, k) / math.sqrt(self.head_dim)
        probs = scores.softmax(-1)
        lam = ((self.lambda_q1 * self.lambda_k1).sum().exp()
               - (self.lambda_q2 * self.lambda_k2).sum().exp() + self.lambda_init)
        weights = probs[:, 0] - lam * probs[:, 1]
        self.last_lambda = lam.detach()
        self.last_negative_fraction = (weights.detach() < 0).float().mean()
        return weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B*S,K,C]→[B*S,C]，不修改KNN/FPS，不建立K平方矩阵。"""
        if x.ndim != 3:
            raise ValueError('Differential pool needs [groups,neighbors,channels]')
        context = torch.bmm(self.weights(x).unsqueeze(1), x).squeeze(1)
        inv_rms = torch.rsqrt(context.square().mean(-1, keepdim=True) + 1e-5)
        return context * inv_rms * self.rms_weight * (1 - self.lambda_init)


class AdaptiveSpectralFilter(nn.Module):
    """ASB启发的额外能量掩码滤波；保留原SECNet逐频率复权重。"""

    def __init__(self, base: nn.Module):
        """共享旧complex_weight；额外谱权重零初始化以保留初始原前向。"""
        super().__init__()
        self.complex_weight = base.complex_weight
        channels = self.complex_weight.shape[1]
        self.complex_weight_high = nn.Parameter(torch.zeros(channels, 2))
        self.threshold_param = nn.Parameter(torch.tensor([.5]))

    def mask(self, spectrum: torch.Tensor) -> torch.Tensor:
        """按每条样本的频率能量中位数归一；沿用作者阈值STE。"""
        energy = spectrum.abs().square().sum(-1)
        normalized = energy / (energy.median(1, keepdim=True).values + 1e-6)
        hard = (normalized > self.threshold_param).to(energy.dtype)
        # 硬掩码前向；threshold代理梯度为1，不是硬阈值的真实导数。
        return ((hard - self.threshold_param).detach() + self.threshold_param).unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """沿原中心序轴rFFT/irFFT；能量高不等价于物理高频或有用信息。"""
        spectrum = torch.fft.rfft(x, dim=1, norm='ortho')
        baseline = spectrum * torch.view_as_complex(self.complex_weight)
        mask = self.mask(spectrum)
        self.last_mask_fraction = mask.detach().mean()
        extra = spectrum * mask * torch.view_as_complex(self.complex_weight_high)
        return torch.fft.irfft(baseline + extra, n=x.shape[1], dim=1, norm='ortho')


def install_component(model: nn.Module, variant: str) -> nn.Module:
    """完整基线构造后单位置替换；新增初始化不扰动主CPU随机流。"""
    if variant == 'off':
        return model
    if variant not in ('diffpool', 'derf', 'asb'):
        raise ValueError('Unknown standalone SECNet component')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(290042)
        if variant == 'diffpool':
            model.aggregation_list[-1] = DifferentialNeighborPool(model.feature_list[-1])
        elif variant == 'derf':
            local = model.conv_list[-1]
            local.net1[1] = DynamicErf(local.net1[0].out_channels)
            local.net2[1] = DynamicErf(local.net2[0].out_channels)
            model.bn_local_list[-1] = DynamicErf(model.feature_list[-1])
        else:
            model.fft_temporal_list[-1] = AdaptiveSpectralFilter(model.fft_temporal_list[-1])
    return model


def component_diagnostics(model: nn.Module) -> dict:
    """读取最近一次前向的标量与参数；不额外前向、不消耗随机数。"""
    report = {}
    for name, module in model.named_modules():
        if isinstance(module, DynamicErf):
            report[name] = dict(alpha=float(module.alpha.detach()),
                                shift=float(module.shift.detach()),
                                saturation=float(getattr(module, 'last_saturation', 0)))
        elif isinstance(module, DifferentialNeighborPool):
            report[name] = dict(lambda_value=float(getattr(module, 'last_lambda', module.lambda_init)),
                                negative_fraction=float(getattr(module, 'last_negative_fraction', 0)))
        elif isinstance(module, AdaptiveSpectralFilter):
            report[name] = dict(threshold=float(module.threshold_param.detach()),
                                mask_fraction=float(getattr(module, 'last_mask_fraction', 0)),
                                extra_weight_norm=float(module.complex_weight_high.detach().norm()))
    return report
