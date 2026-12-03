"""只读真实H5的单条10240点CPU前向；不是GPU冒烟或准确率评估。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def main() -> None:
    """从传入独立包构建正式尺寸网络，记录结构及有限值。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('package', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve()))
    import h5py
    import torch
    from run import make_model, seed_all
    from components import component_diagnostics
    torch.set_num_threads(2)
    job = json.loads((args.package / 'job.json').read_text(encoding='utf-8'))['job']
    seed_all(42)
    model = make_model(job).eval()
    baseline = make_model('baseline').eval()
    with h5py.File(args.data / 'test.h5', 'r') as source:
        points = torch.as_tensor(source['data'][:1]).float().transpose(1, 2)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(points)
    passed = tuple(logits.shape) == (1, 101) and bool(torch.isfinite(logits).all())
    report = dict(job=job, passed=passed, input_shape=list(points.shape),
                  output_shape=list(logits.shape), cpu_forward_seconds=time.perf_counter() - start,
                  parameters=sum(p.numel() for p in model.parameters()),
                  baseline_parameters=sum(p.numel() for p in baseline.parameters()),
                  diagnostics=component_diagnostics(model),
                  gpu_smoke='NOT RUN', accuracy='NOT EVALUATED',
                  note='One real 10240-point sample CPU eval forward, no full-size backward.')
    target = args.package / 'runs/local_check_20261201/full_cpu.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
