"""在模型副本上诊断，恢复随机流，不改变训练前向和BN状态。"""
from __future__ import annotations

import copy
import json
import random
import time
from contextlib import contextmanager

import numpy as np
import torch


@contextmanager
def preserved_rng():
    """保存并恢复Python、NumPy和所有Torch随机状态。"""
    python, numpy = random.getstate(), np.random.get_state()
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(python)
            np.random.set_state(numpy)


def entropy(weights: torch.Tensor) -> dict:
    """最后维为概率分布，分别报告平均熵和平均有效邻居。"""
    h = -(weights * weights.clamp_min(1e-30).log()).sum(-1)
    return dict(entropy=h.mean().item(), effective_neighbors=h.exp().mean().item(),
                support=weights.shape[-1])


def diagnose(model: torch.nn.Module, inputs: torch.Tensor) -> dict:
    """固定种子、eval副本诊断；不在原模型上增加状态。"""
    core = model.module if hasattr(model, 'module') else model
    if not hasattr(core, 'cross_space_block'):
        return {}
    with preserved_rng(), torch.no_grad():
        torch.manual_seed(99173)
        clone = copy.deepcopy(core).eval()
        block = clone.cross_space_block
        block.diagnostics_enabled = True
        clone(inputs)
        result = dict(curvature=block.curvature().item(),
                      temperature=block.temperature_value.item(),
                      residual=block.residual_scale.item(),
                      graph=entropy(block.graph_weights),
                      attention=entropy(block.attention_weights))
        result['attention_per_head'] = [entropy(w) for w in
                                       block.attention_weights.transpose(0, 1)]
        return result


class EpochMetrics:
    """每轮固定首批诊断，记录同步前后向耗时和未裁剪累积梯度。"""

    def __init__(self, model: torch.nn.Module, device: torch.device):
        """仅CSA或显式pilot开启，避免改变历史quick训练路径。"""
        device = torch.device(device)
        core = model.module if hasattr(model, 'module') else model
        self.active = hasattr(core, 'cross_space_block') or getattr(core, 'pilot_metrics', False)
        self.device, self.inputs = device, getattr(core, "_csa_diagnostic_batch", None)
        self.core = core
        self.seconds, self.gradients = [], []
        if self.active and device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

    def begin(self, data: torch.Tensor, batch: int) -> None:
        """首轮缓存诊断批；同步计时避免仅测CUDA异步提交时间。"""
        if not self.active:
            return
        if batch == 0 and self.inputs is None:
            self.inputs = data.detach().clone()
            self.core._csa_diagnostic_batch = self.inputs
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.started = time.perf_counter()

    def end(self, model: torch.nn.Module) -> None:
        """记录前后向耗时与梯度；累积梯度尚未乘回累积次数。"""
        if not self.active:
            return
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.seconds.append(time.perf_counter() - self.started)
        norm = torch.stack([p.grad.detach().float().norm().square()
                            for p in model.parameters() if p.grad is not None]).sum().sqrt()
        self.gradients.append(norm.item())

    def finish(self, model: torch.nn.Module) -> None:
        """先保存训练峰值，再做额外诊断，分别报告峰值范围。"""
        if not self.active:
            return
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else 0
        report = diagnose(model, self.inputs)
        report.update(train_peak_allocated_bytes=peak,
                      forward_backward_seconds=float(np.mean(self.seconds)),
                      accumulated_grad_norm=float(np.mean(self.gradients)))
        if self.device.type == 'cuda':
            report['peak_including_diagnostics_bytes'] = torch.cuda.max_memory_allocated(self.device)
        print('[CSA-DIAGNOSTICS] ' + json.dumps(report), flush=True)
