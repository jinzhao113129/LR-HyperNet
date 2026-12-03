"""快测/全量独立启动准备：固定协议、校验代码与数据、仅GPU0执行。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PACKET = Path(__file__).resolve().parent
BUNDLE = PACKET/'bundle'
PROFILES = {
    'pilot': dict(train=3596, test=934, batch=4, accum=8, epoch=100,
                  patience=15, augment=3, ema=.999, default_variant='attention'),
    'quick': dict(train=3596, test=934, batch=4, accum=8, epoch=300,
                  patience=20, augment=3, ema=.999, default_variant='attention'),
}
FLAGS = {
    'baseline': ['--global_readout', 'off'],
    'attention': ['--global_readout', 'attention'],
    'mean': ['--global_readout', 'mean'],
}



def file_hash(path: Path) -> str:
    """计算文件SHA256，供源代码和运行谱系校验。"""
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_sources() -> dict:
    """只校验隔离快照，拒绝执行与已核对代码不一致的文件。"""
    manifest = json.loads((PACKET/'source_manifest.json').read_text(encoding='utf-8'))
    for name, item in manifest.items():
        path = PACKET/name
        if not path.is_file() or file_hash(path) != item['sha256']:
            raise ValueError(f'快照缺失或SHA改变: {name}')
    return manifest


def build_command(profile: str, variant: str, data: Path, name: str,
                  python: str, seed: int = 42, batch: int | None = None) -> list[str]:
    """固定快测/全量配方，只切换组件；不加载其他实验checkpoint。"""
    if profile not in PROFILES or variant not in FLAGS:
        raise ValueError('未知协议或组件')
    if not re.fullmatch(r'[A-Za-z0-9_]+', name):
        raise ValueError('run-name仅允许字母数字下划线')
    cfg = dict(PROFILES[profile])
    if batch is not None:
        if profile != 'pilot' or batch not in (4, 8, 16):
            raise ValueError('仅pilot允许冻结batch4/8/16')
        cfg.update(batch=batch, accum=32 // batch)
    return [python, str(BUNDLE/'tools/train_frequency_ncaltech.py'),
            '--data_path', str(data.resolve())+os.sep,
            '--num_point', '10240', '--batch_size', str(cfg['batch']),
            '--grad_accum', str(cfg['accum']), '--epoch', str(cfg['epoch']),
            '--patience', str(cfg['patience']), '--early_stop_metric', 'acc',
            '--learning_rate', '0.001', '--optimizer', 'AdamW', '--decay_rate', '0.0001',
            '--num_category', '101', '--log_dir', name, '--log_path', './log/',
            '--log_name', '/'+name, '--augment', str(cfg['augment']),
            '--ema', str(cfg['ema']), '--seed', str(seed), '--gpu', '0']+FLAGS[variant]


def inspect_h5(data: Path, profile: str) -> dict:
    """校验小样本/全量不可混用；读取形状、标签和mark，不加载全部事件。"""
    import h5py
    import numpy as np
    output = {}
    for split in ('train', 'test'):
        path = data/(split+'.h5')
        with h5py.File(path, 'r') as source:
            if not {'data', 'label', 'mark'}.issubset(source.keys()):
                raise ValueError(f'{path}缺data/label/mark')
            shape = source['data'].shape
            count = PROFILES[profile][split]
            if len(shape) != 3 or tuple(shape) != (count, 10240, 4):
                raise ValueError(f'{split}应为{count}×10240×4，实际{shape}')
            labels = np.asarray(source['label']).reshape(-1)
            marks = np.asarray(source['mark']).reshape(-1)
            if len(labels) != count or len(marks) != count:
                raise ValueError(f'{split}标签/mark数量不匹配')
            if not np.isin(labels, np.arange(101)).all():
                raise ValueError('标签超出0..100')
            if len(np.unique(labels)) != 101:
                raise ValueError(f'{split}未覆盖101类别，不是当前目标数据口径')
            order = np.argsort(marks, kind='stable')
            same_mark = marks[order][1:] == marks[order][:-1]
            if np.any(same_mark & (labels[order][1:] != labels[order][:-1])):
                raise ValueError(f'{split}同mark存在不同类别')
            _, occurrences = np.unique(marks, return_counts=True)
            if not np.isfinite(source['data'][0]).all():
                raise ValueError('首条记录有非有限值')
            output[split] = dict(path=str(path), shape=list(shape), bytes=path.stat().st_size, sha256=file_hash(path),
                                 unique_marks=int(len(occurrences)),
                                 windows_per_mark=sorted(set(occurrences.tolist())))
    if profile == 'full' and (output['test']['windows_per_mark'] != [3]
                              or output['train']['windows_per_mark'] != [9]):
        raise ValueError('全量应每train mark九条、test mark三条；请核对数据生成协议')
    return output


def execute(args: argparse.Namespace, report: dict) -> None:
    """新目录执行并留存manifest/日志/退出状态；旧目录拒绝自动续训。"""
    if args.output_root.exists():
        raise FileExistsError('输出根目录已存在，请给新目录，避免自动混入旧checkpoint')
    from gpu_runtime import configure_gpu
    gpu = configure_gpu()
    report['gpu'] = gpu
    report['command'][report['command'].index('--gpu') + 1] = str(gpu['logical_device'])
    smoke = json.loads(args.smoke_result.read_text(encoding='utf-8'))
    if not smoke.get('passed') or smoke.get('batch') != report['settings']['batch']:
        raise ValueError('需要相同batch的真实GPU冒烟通过记录')
    expected = file_hash(PACKET/'source_manifest.json')
    if smoke.get('source_manifest_sha256') != expected:
        raise ValueError('冒烟后源码发生变化')
    if smoke.get('data') != report['data'] or gpu['uuid'] != smoke['gpu']['uuid']:
        raise ValueError('冒烟数据或GPU与训练不同')
    if report['variant'] not in [r['variant'] for r in smoke['results']]:
        raise ValueError('冒烟未包含所选模式')
    args.output_root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONHASHSEED=str(args.seed),
               CSA_PILOT='1' if report['profile'] == 'pilot' else '0')
    env['PYTHONPATH'] = os.pathsep.join(str(BUNDLE/p) for p in ('', 'models', 'tools'))
    report.update(status='starting', launcher_pid=os.getpid())
    manifest = args.output_root/'launch_manifest.json'
    manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with (args.output_root/'train.log').open('x', encoding='utf-8') as log:
        process = subprocess.Popen(report['command'], cwd=args.output_root,
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        report.update(status='running', training_pid=process.pid)
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        code = process.wait()
    report.update(status='completed' if code == 0 else 'failed', returncode=code)
    manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if code:
        raise SystemExit(code)


def entry(profile: str) -> None:
    """默认只打印计划；--check-data可读检查，--execute才真正启动训练。"""
    cfg = PROFILES[profile]
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--variant', choices=FLAGS, default=cfg['default_variant'])
    parser.add_argument('--run-name')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, choices=[4, 8, 16])
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--smoke-result', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.batch is not None:
        if profile != 'pilot':
            parser.error('--batch只用于pilot')
        cfg = dict(cfg, batch=args.batch, accum=32 // args.batch)
    name = args.run_name or f'secnet_{profile}_{args.variant}_s{args.seed}_20261126_readout'
    sources = verify_sources()
    report = dict(profile=profile, variant=args.variant, settings=cfg, seed=args.seed,
                  run_name=name, output_root=str(args.output_root.resolve()),
                  source_sha={k: v['sha256'] for k, v in sources.items()},
                  command=build_command(profile, args.variant, args.data_path,
                                        name, args.python, args.seed, args.batch))
    if args.check_data or args.execute:
        report['data'] = inspect_h5(args.data_path, profile)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.execute:
        if args.smoke_result is None:
            parser.error("--execute需要--smoke-result")
        execute(args, report)
