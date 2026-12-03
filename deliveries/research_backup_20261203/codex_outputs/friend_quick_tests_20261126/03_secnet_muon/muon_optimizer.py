"""Muon隐藏矩阵更新与AdamW辅助更新；只改变优化器，不改变网络。"""
from __future__ import annotations

import math
import torch
from torch import nn


def orthogonalize(matrix: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """将二维梯度用Muon五步Newton–Schulz近似正交化。"""
    if matrix.ndim != 2:
        raise ValueError('Muon requires a flattened matrix')
    x = matrix.to(torch.bfloat16)
    transpose = x.shape[0] > x.shape[1]
    if transpose:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    return (x.T if transpose else x).to(matrix.dtype)


def parameter_groups(model: nn.Module, lr: float, muon_lr: float,
                     weight_decay: float) -> tuple[list[dict], list[dict]]:
    """仅隐藏Linear/Conv矩阵使用Muon，FFT/输入/输出/标量用AdamW。"""
    eligible = set()
    final = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    for name, module in model.named_modules():
        hidden = not (name.startswith('embed') or name.startswith('embedding'))
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)) and hidden and name != final:
            eligible.add(id(module.weight))
    groups = [dict(params=[], lr=muon_lr, kind='muon', weight_decay=weight_decay),
              dict(params=[], lr=lr, kind='adamw', weight_decay=weight_decay)]
    report = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        index = 0 if id(param) in eligible else 1
        groups[index]['params'].append(param)
        report.append(dict(name=name, shape=list(param.shape), kind=groups[index]['kind']))
    return [g for g in groups if g['params']], report


class MuonWithAdamW(torch.optim.Optimizer):
    """单设备Muon+AdamW，跳过无梯度参数，完整支持state_dict和调度器。"""

    def __init__(self, groups: list[dict]):
        """接收显式参数分组；Muon动量0.95、AdamW沿用默认0.9/0.999。"""
        super().__init__(groups, dict(momentum=.95, betas=(.9, .999), eps=1e-8))

    @torch.no_grad()
    def step(self, closure=None):
        """执行更新；None梯度不做衰减或状态更新。"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group['params']:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError('Sparse gradients are unsupported')
                state = self.state[param]
                param.mul_(1 - group['lr'] * group['weight_decay'])
                if group['kind'] == 'muon':
                    self._muon(param, state, group)
                else:
                    self._adamw(param, state, group)
        return loss

    def _muon(self, param: torch.Tensor, state: dict, group: dict) -> None:
        """卷积先展平为[out,in×kernel]，不错误地逐核轴正交化。"""
        momentum = state.setdefault('momentum_buffer', torch.zeros_like(param))
        momentum.lerp_(param.grad, 1 - group['momentum'])
        update = param.grad.lerp(momentum, group['momentum']).flatten(1)
        update = orthogonalize(update)
        scale = math.sqrt(max(1, update.shape[0] / update.shape[1]))
        param.add_(update.reshape_as(param), alpha=-group['lr'] * scale)

    def _adamw(self, param: torch.Tensor, state: dict, group: dict) -> None:
        """标准AdamW辅助更新，含偏差修正和解耦权重衰减。"""
        beta1, beta2 = group['betas']
        state['step'] = state.get('step', 0) + 1
        first = state.setdefault('exp_avg', torch.zeros_like(param))
        second = state.setdefault('exp_avg_sq', torch.zeros_like(param))
        first.lerp_(param.grad, 1 - beta1)
        second.mul_(beta2).addcmul_(param.grad, param.grad, value=1 - beta2)
        correction1 = 1 - beta1 ** state['step']
        correction2 = 1 - beta2 ** state['step']
        denominator = second.sqrt() / math.sqrt(correction2) + group['eps']
        param.addcdiv_(first, denominator, value=-group['lr'] / correction1)
