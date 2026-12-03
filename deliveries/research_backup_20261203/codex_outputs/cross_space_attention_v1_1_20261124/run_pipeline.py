"""融合正常结束后评估，完成CSA测速并串行运行三臂；异常立即停止。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from launch_common import verify_sources

PACKET = Path(__file__).resolve().parent


def run_step(name: str, command: list[str], output: Path) -> None:
    """每一步独立日志，失败抛出异常，不越过验收继续运行。"""
    print(json.dumps(dict(event='starting', step=name, command=command)), flush=True)
    with (output / f'{name}.log').open('x') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(json.dumps(dict(event='completed', step=name)), flush=True)


def process_alive(pid: int) -> bool:
    """读取Linux进程状态，将已退出或僵尸视为结束，不发信号。"""
    path = Path(f'/proc/{pid}/stat')
    try:
        return path.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def wait_for_fusion(args: argparse.Namespace) -> None:
    """等待已核实融合PID，消失后还要有正常结束标记，否则停下。"""
    while process_alive(args.wait_pid):
        command = Path(f'/proc/{args.wait_pid}/cmdline').read_bytes().decode().replace('\0', ' ')
        if 'hgate_cosine_quick_20261123' not in command:
            raise RuntimeError('PID身份改变，停止等待，避免误判')
        time.sleep(60)
    if 'End of training' not in args.fusion_log.read_text(errors='replace'):
        raise RuntimeError('融合进程消失但没有正常结束标记；不把异常退出当收敛')


def evaluate_four(checkpoints: Path, data: Path, output: Path, prefix: str) -> None:
    """固定seed42/batch4，逐个评估best/last的raw和EMA。"""
    for which in ('best', 'last'):
        for weights in ('raw', 'ema'):
            name = f'{prefix}_{which}_{weights}'
            run_step(name, [sys.executable, str(PACKET / 'evaluate.py'),
                           '--checkpoint', str(checkpoints / f'{which}_checkpoint.pth'),
                           '--data', str(data), '--output', str(output / f'{name}.npz'),
                           '--weights', weights, '--seed', '42', '--batch', '4'], output)


def execute_pipeline(args: argparse.Namespace) -> None:
    """严格串行接续；主终点固定为各臂raw-best，EMA不用于挑选。"""
    wait_for_fusion(args)
    checkpoint = args.fusion_root / 'log/classification/secnet_quick_fusion_s42_20261123/checkpoints'
    evaluate_four(checkpoint, args.data, args.output, 'fusion')
    run_step('benchmark', [sys.executable, str(PACKET / 'benchmark_batches.py'),
                          '--data', str(args.data), '--output', str(args.output / 'benchmark')], args.output)
    recipe = json.loads((args.output / 'benchmark/frozen_recipe.json').read_text())
    for variant in ('baseline', 'euclidean', 'hyperbolic'):
        name = f'csa_pilot_{variant}_s42'
        root = args.output / 'runs' / name
        run_step(name, [sys.executable, str(PACKET / 'run_pilot.py'), '--variant', variant,
                       '--data-path', str(args.data), '--output-root', str(root),
                       '--run-name', name, '--batch', str(recipe['batch']), '--execute'], args.output)
        evaluate_four(root / 'log/classification' / name / 'checkpoints', args.data, args.output, variant)
    from compare_paired import compare
    pairs = {}
    for first, second in [('baseline', 'euclidean'), ('baseline', 'hyperbolic'), ('euclidean', 'hyperbolic')]:
        pairs[f'{first}_vs_{second}'] = compare(args.output / f'{first}_best_raw.npz',
                                                args.output / f'{second}_best_raw.npz')
    (args.output / 'paired_results.json').write_text(json.dumps(pairs, indent=2))
    print('PIPELINE_COMPLETED', flush=True)


def main() -> None:
    """使用唯一目录和非阻塞文件锁；不创建重复队列，不碰GPU1。"""
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fusion-root', type=Path, required=True)
    parser.add_argument('--fusion-log', type=Path, required=True)
    parser.add_argument('--wait-pid', type=int, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('本批只授权GPU0，必须显式CUDA_VISIBLE_DEVICES=0')
    verify_sources()
    with (PACKET / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True, exist_ok=False)
        try:
            execute_pipeline(args)
        except Exception as error:
            (args.output / 'failure.json').write_text(json.dumps(dict(error=repr(error))))
            raise


if __name__ == '__main__':
    main()
