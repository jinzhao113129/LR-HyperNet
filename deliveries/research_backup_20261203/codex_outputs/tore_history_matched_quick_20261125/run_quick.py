"""近期历史单组件快测启动器：默认只打印命令，数据未验证时禁止启动。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / 'bundle'
for folder in (BUNDLE, BUNDLE / 'models', BUNDLE / 'tools'):
    sys.path.insert(0, str(folder))
from tore_data import check_cache, digest


def verify_sources() -> None:
    """启动前检查整个独立快照；未冻结、缺文件或源码变化均拒绝执行。"""
    manifest = json.loads((ROOT / 'source_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        path = ROOT / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError('源码摘要不匹配：' + name)


def command(cache: Path, mode: str, batch: int) -> list[str]:
    """冻结100轮/增强3/EMA/seed42；control只去掉历史，不改变缓存样本。"""
    if batch not in (4, 8) or mode not in ('history', 'control'):
        raise ValueError('仅支持已定义history/control和batch4/8')
    return [sys.executable, str(BUNDLE / 'tools/train_frequency_ncaltech.py'),
        '--data_path', str(cache.resolve()) + os.sep, '--num_point', '10240',
        '--batch_size', str(batch), '--grad_accum', str(32 // batch),
        '--epoch', '100', '--patience', '15', '--early_stop_metric', 'acc',
        '--learning_rate', '0.001', '--optimizer', 'AdamW', '--decay_rate', '0.0001',
        '--num_category', '101', '--augment', '3', '--ema', '0.999', '--seed', '42',
        '--gpu', '0', '--log_dir', 'tore_matched_' + mode + '_s42', '--log_path', './log/',
        '--log_name', '/tore_matched_' + mode + '_s42', '--tore_mode', mode,
        '--tore_cache', str(cache.resolve()), '--tore_cache_sha256',
        digest(cache / 'cache_manifest.json')]


def validate_resume(output: Path, cache: Path, mode: str, batch: int) -> None:
    """新训不复用旧目录；续训需原配置及last、smoke验收都存在。"""
    saved = json.loads((output / 'launch_manifest.json').read_text(encoding='utf-8'))
    expected = dict(mode=mode, batch=batch, cache_sha256=digest(cache / 'cache_manifest.json'),
                    source_manifest_sha256=digest(ROOT / 'source_manifest.json'))
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError('续训配置、源码或缓存变化')
    checkpoint = output / 'log/classification' / ('tore_matched_' + mode + '_s42')
    if not (checkpoint / 'checkpoints/last_checkpoint.pth').is_file():
        raise ValueError('缺last checkpoint，不能以续训名义从零开始')


def execute(args: argparse.Namespace, cmd: list[str]) -> None:
    """仅用户显式execute时占GPU；不终止其他任务，默认只允许GPU0。"""
    from datetime import datetime
    from gpu_runtime import configure_gpu
    if os.environ.get('CUDA_VISIBLE_DEVICES') is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    smoke = json.loads(args.smoke_result.read_text(encoding='utf-8'))
    expected_hash = digest(args.cache / 'cache_manifest.json')
    if not smoke.get('passed') or smoke.get('batch') != args.batch:
        raise ValueError('需要相同batch的真实GPU冒烟通过记录')
    if smoke.get('cache_sha256') != expected_hash or smoke.get('mode') != args.mode:
        raise ValueError('GPU冒烟缓存或组件不一致')
    if smoke.get('source_manifest_sha256') != digest(ROOT / 'source_manifest.json'):
        raise ValueError('GPU冒烟后源码变化')
    if args.resume:
        validate_resume(args.output, args.cache, args.mode, args.batch)
    elif args.output.exists():
        raise FileExistsError('新训练必须用新目录；续训显式--resume')
    gpu = configure_gpu()
    if gpu['index'] != 0 or gpu['uuid'] != smoke['gpu']['uuid']:
        raise ValueError('仅GPU0获准，且需与冒烟GPU相同')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(mode=args.mode, batch=args.batch, cache_sha256=expected_hash,
        source_manifest_sha256=digest(ROOT / 'source_manifest.json'), gpu=gpu, command=cmd)
    if not args.resume:
        (args.output / 'launch_manifest.json').write_text(json.dumps(report, indent=2))
    env = dict(os.environ, PYTHONHASHSEED='42',
        PYTHONPATH=os.pathsep.join(map(str, (BUNDLE, BUNDLE / 'models', BUNDLE / 'tools'))))
    name = 'train_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.log'
    with (args.output / name).open('x', encoding='utf-8') as log:
        process = subprocess.run(cmd, cwd=args.output, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, check=False)
    if process.returncode:
        raise SystemExit(process.returncode)


def main() -> None:
    """数据不完整时非零退出；默认不创建输出或启动后台进程。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['history', 'control'], default='history')
    parser.add_argument('--batch', type=int, choices=[4, 8], default=8)
    parser.add_argument('--smoke-result', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    verify_sources()
    check_cache(args.cache)
    cmd = command(args.cache, args.mode, args.batch)
    print(json.dumps(dict(command=cmd, execute=args.execute), ensure_ascii=False, indent=2))
    if args.execute:
        if args.smoke_result is None:
            parser.error('--execute需要--smoke-result')
        execute(args, cmd)


if __name__ == '__main__':
    main()
