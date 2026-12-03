"""只做三臂真实10240点五步冒烟，不启动pilot训练。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from gpu_runtime import configure_gpu
from launch_common import BUNDLE, file_hash, inspect_h5, verify_sources


def run_arm(variant: str, data: torch.Tensor, labels: torch.Tensor, seed: int) -> dict:
    """相同初始化和批次，FP32 AdamW五步，记录有限梯度与耗时。"""
    from models.FECNet import FECNet
    from csa_diagnostics import diagnose
    from train_frequency_ncaltech import cal_loss
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = FECNet(101, use_cross_space_attention=variant != 'baseline',
                   csa_geometry='euclidean' if variant == 'euclidean' else 'hyperbolic').cuda().train()
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    torch.cuda.reset_peak_memory_stats()
    steps = []
    for step in range(5):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model(data)
        loss = cal_loss(output, labels)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = torch.isfinite(output).all() & torch.isfinite(loss)
        finite &= torch.stack([torch.isfinite(g).all() for g in grads]).all()
        if not finite.item():
            raise FloatingPointError(f'{variant} step{step}: 非有限值')
        norm = torch.stack([g.float().norm().square() for g in grads]).sum().sqrt().item()
        optimizer.step()
        torch.cuda.synchronize()
        steps.append(dict(step=step, seconds=time.perf_counter() - start,
                          loss=loss.item(), grad_norm=norm))
    peak = torch.cuda.max_memory_allocated()
    diagnostic = diagnose(model, data)
    return dict(variant=variant, trainable_parameters=parameters, steps=steps,
                mean_seconds_warm=float(np.mean([s['seconds'] for s in steps[1:]])),
                peak_allocated_bytes=peak, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                peak_including_diagnostics_bytes=torch.cuda.max_memory_allocated(),
                diagnostics=diagnostic)


def main() -> None:
    """校验代码和真实H5、选择空闲GPU，逐臂写入不覆盖的结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=4, choices=[4, 8, 16])
    parser.add_argument('--variant', choices=['all', 'baseline', 'euclidean', 'hyperbolic'], default='all')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sources = verify_sources()
    dataset = inspect_h5(args.data, 'pilot')
    gpu = configure_gpu()
    torch.cuda.set_device(gpu['logical_device'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for folder in (BUNDLE, BUNDLE / 'models', BUNDLE / 'tools'):
        sys.path.insert(0, str(folder))
    import h5py
    with h5py.File(args.data / 'train.h5') as source:
        data = torch.tensor(source['data'][:args.batch], dtype=torch.float32).transpose(1, 2).cuda()
        labels = torch.tensor(source['label'][:args.batch].reshape(-1), dtype=torch.long).cuda()
    report = dict(gpu=gpu, data=dataset, sources=sources, results=[], passed=False,
                  batch=args.batch, input='first train rows; real 10240 points; FP32; five AdamW steps')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for variant in (('baseline', 'euclidean', 'hyperbolic') if args.variant == 'all' else (args.variant,)):
            torch.cuda.empty_cache()
            report['results'].append(run_arm(variant, data, labels, 42))
            args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        base = report['results'][0]
        for row in report['results']:
            row['time_ratio'] = row['mean_seconds_warm'] / base['mean_seconds_warm']
            row['parameter_ratio'] = row['trainable_parameters'] / base['trainable_parameters']
        report['passed'] = all(r['time_ratio'] <= 1.2 and
                               r['peak_including_diagnostics_bytes'] <= 24 * 1024**3
                               for r in report['results'])
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
