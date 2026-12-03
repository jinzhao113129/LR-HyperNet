"""单卡串行运行三个冻结快测包，失败停止，重启后恢复未完成项。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PACKAGES = ('secnet_trendcal_quick_20261201', 'secnet_php_quick_20261201',
            'secnet_fdpoint_quick_20261201', 'imp_hgate_lorentz_pointgp_quick_20261201')


def save(path: Path, value: dict) -> None:
    """原子保存队列状态。"""
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def complete(output: Path) -> bool:
    """核对四组最终评估及934条预测文件是否齐全。"""
    report = output / 'evaluation.json'
    if not report.exists():
        return False
    values = json.loads(report.read_text(encoding='utf-8'))
    names = ('best_raw', 'best_ema', 'last_raw', 'last_ema')
    return all(name in values and values[name]['count'] == 934
               and (output / (name + '.npz')).is_file() for name in names)


def call(command: list[str], cwd: Path, log: Path) -> None:
    """同步执行子进程并追加日志；错误立即停止队列。"""
    with log.open('a', encoding='utf-8') as stream:
        stream.write('\n' + json.dumps(command, ensure_ascii=False) + '\n')
        stream.flush()
        subprocess.run(command, cwd=cwd, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def run_item(package: Path, output: Path, args) -> None:
    """检查、五步冒烟、训练和四组评估；已有last时严格续训。"""
    base = [sys.executable, str(package / 'run.py')]
    common = ['--data', str(args.data), '--gpu', str(args.gpu),
              '--batch', str(args.batch), '--output', str(output)]
    log = output.with_suffix('.console.log')
    call(base + ['check'] + common, package, log)
    if complete(output):
        return
    smoke = output.with_suffix('.smoke.json')
    if not smoke.exists():
        call(base + ['smoke', '--data', str(args.data), '--gpu', str(args.gpu),
                     '--batch', str(args.batch), '--output', str(smoke)], package, log)
    if output.exists() and not (output / 'last.pth').exists():
        raise RuntimeError('已有输出目录但无last，请人工检查后使用新OUT: ' + str(output))
    if (output / '.running.lock').exists():
        raise RuntimeError('发现训练锁，不能自动判为陈旧锁，请核实: ' + str(output))
    if (output / 'last.pth').exists():
        import torch
        payload = torch.load(output / 'last.pth', map_location='cpu', weights_only=False)
        finished = payload['epoch'] >= 99 or payload['no_improve'] >= 15
        del payload
        if finished:
            call(base + ['evaluate'] + common, package, log)
            if not complete(output):
                raise RuntimeError('补评结果不完整')
            return
    command = base + ['train'] + common + ['--smoke', str(smoke)]
    if (output / 'last.pth').exists():
        command += ['--resume', str(output / 'last.pth')]
    call(command, package, log)
    if not complete(output):
        raise RuntimeError('训练返回但四组最终评估不完整: ' + str(output))


def main() -> None:
    """显式指定唯一GPU及绝对数据、输出目录，锁定队列配置。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--batch', type=int, choices=(4, 8, 16), default=8)
    args = parser.parse_args()
    if not args.data.is_absolute() or not args.output.is_absolute():
        raise ValueError('DATA和OUT必须是绝对路径')
    root = Path(__file__).resolve().parent
    identity = dict(data=str(args.data.resolve()), gpu=args.gpu, batch=args.batch,
                    packages={name: hashlib.sha256((root / name / 'source_manifest.json')
                              .read_bytes()).hexdigest() for name in PACKAGES})
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.output / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = args.output / 'queue_config.json'
        if config.exists() and json.loads(config.read_text()) != identity:
            raise ValueError('队列身份不同，请使用新OUT')
        save(config, identity)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        os.environ['PYTHONHASHSEED'] = '42'
        os.environ['PYTHONUNBUFFERED'] = '1'
        state = dict(status='running', completed=[])
        try:
            for name in PACKAGES:
                state.update(current=name, updated=time.time())
                save(args.output / 'queue_status.json', state)
                print('START ' + name, flush=True)
                run_item(root / name, args.output / name, args)
                state['completed'].append(name)
                print('DONE ' + name, flush=True)
            state.update(status='completed', updated=time.time())
            save(args.output / 'queue_status.json', state)
        except BaseException as error:
            state.update(status='failed', error=str(error), updated=time.time())
            save(args.output / 'queue_status.json', state)
            raise


if __name__ == '__main__':
    main()
