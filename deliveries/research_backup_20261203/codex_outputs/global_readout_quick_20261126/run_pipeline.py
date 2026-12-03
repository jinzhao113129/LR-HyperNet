"""显式启动才接续：前序正常完成、真实空闲、冒烟通过后运行读出快测。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from launch_common import PACKET, verify_sources


def previous_completed(state: dict, expected: Path) -> bool:
    """只接受指定前序队列正常完成；失败不当作可接续。"""
    if state.get('phase') == 'failed':
        raise RuntimeError('前序失败，停止接续')
    if state.get('phase') != 'completed':
        return False
    if Path(state.get('run_root', '')).resolve() != expected.resolve():
        raise ValueError('前序输出与冻结目标不一致')
    manifest = json.loads((expected / 'launch_manifest.json').read_text())
    command = manifest['command']
    name = command[command.index('--log_dir') + 1]
    last = expected / 'log/classification' / name / 'checkpoints/last_checkpoint.pth'
    if not last.is_file():
        raise ValueError('前序完成但缺last权重')
    return True


def run(args: argparse.Namespace, name: str, command: list[str]) -> None:
    """保存每个步骤日志与PID；非零退出停止，不覆盖历史日志。"""
    with (args.output / (name + '.log')).open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'),
                                   stdout=log, stderr=subprocess.STDOUT)
        (args.output / 'state.json').write_text(json.dumps(
            dict(phase=name, child_pid=process.pid, command=command), indent=2))
        code = process.wait()
    if code:
        raise RuntimeError(f'{name}失败，退出码{code}')


def wait_upstream(args: argparse.Namespace) -> None:
    """只读前序状态；等待不占GPU，不因估时结束而抢卡。"""
    if args.after_state is None:
        return
    while True:
        state = json.loads(args.after_state.read_text())
        if previous_completed(state, args.expected_upstream):
            return
        (args.output / 'state.json').write_text(json.dumps(
            dict(phase='waiting_for_previous', previous=state.get('phase'))))
        time.sleep(60)


def execute(args: argparse.Namespace) -> None:
    """同一输出加锁；逐模式训练与四次固定种子评估，默认只跑attention。"""
    import fcntl
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(args.output) + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(exist_ok=False)
        try:
            wait_upstream(args)
            steps(args)
            (args.output / 'state.json').write_text(json.dumps(dict(phase='completed')))
        except Exception as error:
            (args.output / 'state.json').write_text(json.dumps(
                dict(phase='failed', error=repr(error))))
            raise


def steps(args: argparse.Namespace) -> None:
    """三模式冒烟之后，执行明确指定的训练模式，不自动增加实验。"""
    idle = [sys.executable, str(PACKET / 'wait_gpu_idle.py'), '--timeout', '1800']
    smoke = args.output / 'smoke_b8.json'
    run(args, 'smoke_idle', idle)
    run(args, 'smoke', [sys.executable, str(PACKET / 'smoke_gpu.py'),
        '--data', str(args.data), '--batch', '8', '--output', str(smoke)])
    for mode in args.variants:
        target = args.output / mode
        run(args, mode + '_idle', idle)
        run(args, mode + '_train', [sys.executable, str(PACKET / 'run_pilot.py'),
            '--data-path', str(args.data), '--output-root', str(target),
            '--variant', mode, '--batch', '8', '--smoke-result', str(smoke), '--execute'])
        weights = target / 'log/classification' / f'secnet_pilot_{mode}_s42_20261126_readout/checkpoints'
        for stem in ('best', 'last'):
            for kind in ('raw', 'ema'):
                name = f'{mode}_{stem}_{kind}'
                run(args, name + '_idle', idle)
                run(args, name, [sys.executable, str(PACKET / 'evaluate.py'),
                    '--checkpoint', str(weights / (stem + '_checkpoint.pth')),
                    '--data', str(args.data), '--output', str(args.output / (name + '.npz')),
                    '--weights', kind, '--seed', '42', '--batch', '8'])


def main() -> None:
    """默认打印准备状态；--execute才会创建队列或使用GPU。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', choices=['baseline', 'attention', 'mean'],
                        default=['attention'])
    parser.add_argument('--after-state', type=Path)
    parser.add_argument('--expected-upstream', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if bool(args.after_state) != bool(args.expected_upstream):
        parser.error('前序状态与目标输出需同时指定')
    if len(set(args.variants)) != len(args.variants):
        parser.error('不允许重复模式')
    verify_sources()
    if args.execute:
        execute(args)
    else:
        print(json.dumps(dict(prepared=True, execute=False, variants=args.variants)))


if __name__ == '__main__':
    main()
