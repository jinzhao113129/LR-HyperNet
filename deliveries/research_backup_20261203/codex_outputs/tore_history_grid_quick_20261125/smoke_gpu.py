"""显式运行的五步真实10240点GPU冒烟；本脚本不会自动占用正在用的卡。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from run_quick import verify_sources
from tore_data import HistoryDataset, check_cache, digest
from models.FECNet import FECNet


def five_steps(model: torch.nn.Module, points: torch.Tensor,
               labels: torch.Tensor, mode: str) -> dict:
    """同步计时五次前后向，逐步检查梯度；返回吞吐和峰值显存。"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    durations, losses = [], []
    history_grad = 0.0
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model(points)
        targets = torch.zeros_like(logits).scatter_(1, labels[:, None], 1)
        targets = targets * .8 + (1 - targets) * .2 / (logits.shape[1] - 1)
        loss = -(targets * F.log_softmax(logits, dim=1)).sum(1).mean()
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise FloatingPointError('logits/loss非有限值')
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError('梯度非有限值：' + name)
            if 'tore_projection' in name and parameter.grad is not None:
                history_grad += parameter.grad.abs().sum().item()
        optimizer.step()
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        losses.append(loss.item())
    if mode == 'history' and history_grad <= 0:
        raise RuntimeError('历史投影没有有效梯度')
    peak = torch.cuda.max_memory_reserved()
    total = torch.cuda.get_device_properties(points.device).total_memory
    free, _ = torch.cuda.mem_get_info(points.device)
    return dict(passed=peak <= .9 * total and free >= .1 * total,
                history_gradient_l1=history_grad, losses=losses,
                seconds_per_step=durations, samples_per_second=len(points) / (sum(durations) / 5),
                peak_reserved_bytes=peak, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                total_bytes=total, free_bytes_after_steps=free)


def main() -> None:
    """先校验来源和缓存，再挑GPU0；新结果不覆盖旧结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['history', 'control'], default='history')
    parser.add_argument('--batch', choices=[4, 8], type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('不覆盖旧冒烟记录')
    verify_sources()
    check_cache(args.cache)
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    from gpu_runtime import configure_gpu
    gpu = configure_gpu()
    if gpu['index'] != 0:
        raise ValueError('仅GPU0获准')
    torch.cuda.set_device(gpu['logical_device'])
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    dataset = HistoryDataset(args.cache / 'train.h5', args.mode)
    data = [dataset[index] for index in range(args.batch)]
    points = torch.stack([row[0] for row in data]).transpose(1, 2).cuda()
    labels = torch.stack([row[1] for row in data]).cuda()
    model = FECNet(num_classes=101, use_tore_history=args.mode == 'history').cuda().train()
    try:
        result = five_steps(model, points, labels, args.mode)
    except Exception as error:
        args.output.write_text(json.dumps(dict(passed=False, error=repr(error),
            batch=args.batch, mode=args.mode)), encoding='utf-8')
        raise
    result.update(batch=args.batch, mode=args.mode, gpu=gpu,
        cache_sha256=digest(args.cache / 'cache_manifest.json'),
        source_manifest_sha256=digest(Path(__file__).parent / 'source_manifest.json'))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
    if not result['passed']:
        raise SystemExit('显存余量不足；另测batch4/累积8，不自动启动训练')


if __name__ == '__main__':
    main()
