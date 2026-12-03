"""隔离进程测三臂batch4/8/16，冻结共同可行的最高吞吐配置。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def select_recipe(rows: list[dict], variants: tuple = ('baseline', 'euclidean', 'hyperbolic')) -> dict:
    """三臂均稳定、保留10%总显存、耗时增幅不超20%才可选。"""
    candidates = []
    for batch in (4, 8, 16):
        group = [r for r in rows if r['batch'] == batch and r.get('result')]
        if len(group) != len(variants) or {r['variant'] for r in group} != set(variants):
            continue
        by_name = {r['variant']: r['result'] for r in group}
        base_time = by_name.get('baseline', {}).get('mean_seconds_warm')
        if any(r['peak_including_diagnostics_bytes'] > .9 * row['total_memory_bytes']
               or r['peak_reserved_bytes'] > .9 * row['total_memory_bytes']
               or (base_time is not None and r['mean_seconds_warm'] > 1.2 * base_time)
               for row in group for r in [row['result']]):
            continue
        throughput = min(batch / r['mean_seconds_warm'] for r in by_name.values())
        candidates.append(dict(batch=batch, grad_accum=32 // batch,
                               worst_arm_samples_per_second=throughput))
    if not candidates:
        raise RuntimeError('没有同时通过三臂稳定性/效率/显存门槛的配置；停止，不启动训练')
    return max(candidates, key=lambda r: (r['worst_arm_samples_per_second'], -r['batch']))


def main() -> None:
    """每个组合独立CUDA进程，OOM仅排除该配置，其余异常立即停止。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for batch in (4, 8, 16):
        for variant in ('hyperbolic',):
            stem = args.output / f'{variant}_b{batch}'
            command = [sys.executable, str(Path(__file__).with_name('smoke_gpu.py')),
                       '--data', str(args.data), '--output', str(stem.with_suffix('.json')),
                       '--batch', str(batch), '--variant', variant]
            with stem.with_suffix('.log').open('x') as log:
                run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            row = dict(batch=batch, variant=variant, returncode=run.returncode)
            if run.returncode:
                error = stem.with_suffix('.log').read_text(errors='replace').lower()
                if 'out of memory' not in error:
                    raise RuntimeError(f'{stem}发生非OOM错误，停止流水线')
                row['error'] = 'OOM'
            else:
                report = json.loads(stem.with_suffix('.json').read_text())
                row.update(result=report['results'][0],
                           total_memory_bytes=report['gpu']['memory_total_mib'] * 1024**2)
            rows.append(row)
            (args.output / 'progress.json').write_text(json.dumps(rows, indent=2))
    recipe = select_recipe(rows, variants=('hyperbolic',))
    recipe.update(experiment='single_csa_hyperbolic', matched_controls=False)
    (args.output / 'frozen_recipe.json').write_text(json.dumps(recipe, indent=2))
    print(json.dumps(recipe), flush=True)


if __name__ == '__main__':
    main()
