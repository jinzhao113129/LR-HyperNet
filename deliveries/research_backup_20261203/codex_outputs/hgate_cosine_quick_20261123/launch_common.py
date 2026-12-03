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
    'quick': dict(train=3596, test=934, batch=4, accum=8, epoch=300,
                  patience=20, augment=3, ema=.999, default_variant='fusion'),
    'full': dict(train=62703, test=5226, batch=16, accum=2, epoch=150,
                 patience=0, augment=0, ema=0., default_variant='hgate'),
}
FLAGS = {'fusion': ['--hyperbolic_gate', '--remote_g16', '--g16_treatment', 'cosine_near'],
         'hgate': ['--hyperbolic_gate'],
         'cosine': ['--remote_g16', '--g16_treatment', 'cosine_near']}


def file_hash(path: Path) -> str:
    """计算文件SHA256，供源代码和运行谱系校验。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources() -> dict:
    """只校验隔离快照，拒绝执行与已核对代码不一致的文件。"""
    manifest = json.loads((PACKET/'source_manifest.json').read_text(encoding='utf-8'))
    for name, item in manifest.items():
        path = BUNDLE/name
        if not path.is_file() or file_hash(path) != item['sha256']:
            raise ValueError(f'快照缺失或SHA改变: {name}')
    return manifest


def build_command(profile: str, variant: str, data: Path, name: str,
                  python: str, seed: int = 42) -> list[str]:
    """固定快测/全量配方，只切换组件；不加载其他实验checkpoint。"""
    if profile not in PROFILES or variant not in FLAGS:
        raise ValueError('未知协议或组件')
    if not re.fullmatch(r'[A-Za-z0-9_]+', name):
        raise ValueError('run-name仅允许字母数字下划线')
    cfg = PROFILES[profile]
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
            output[split] = dict(path=str(path), shape=list(shape), bytes=path.stat().st_size,
                                 unique_marks=int(len(occurrences)),
                                 windows_per_mark=sorted(set(occurrences.tolist())))
    if profile == 'full' and (output['test']['windows_per_mark'] != [3]
                              or output['train']['windows_per_mark'] != [9]):
        raise ValueError('全量应每train mark九条、test mark三条；请核对数据生成协议')
    return output


def require_gpu0_idle() -> None:
    """只允许物理GPU0，存在其他计算进程时退出，不kill或改他人任务。"""
    if os.name == 'nt':
        raise RuntimeError('训练入口面向Linux GPU服务器；本地只做准备和CPU测试')
    command = ['nvidia-smi', '--id=0', '--query-compute-apps=pid', '--format=csv,noheader,nounits']
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    if any(line.strip().isdigit() for line in result.stdout.splitlines()):
        raise RuntimeError('GPU0已有计算进程，未启动新训练')
    state = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.used,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True,
                           text=True, check=True)
    memory, utilization = [int(v.strip()) for v in state.stdout.strip().split(',')]
    if memory > 1024 or utilization > 5:
        raise RuntimeError('GPU0尚未空闲，未启动新训练')


def execute(args: argparse.Namespace, report: dict) -> None:
    """新目录执行并留存manifest/日志/退出状态；旧目录拒绝自动续训。"""
    if args.output_root.exists():
        raise FileExistsError('输出根目录已存在，请给新目录，避免自动混入旧checkpoint')
    require_gpu0_idle()
    args.output_root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED=str(args.seed))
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
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    name = args.run_name or f'secnet_{profile}_{args.variant}_s{args.seed}_20261123'
    sources = verify_sources()
    report = dict(profile=profile, variant=args.variant, settings=cfg, seed=args.seed,
                  run_name=name, output_root=str(args.output_root.resolve()),
                  source_sha={k: v['sha256'] for k, v in sources.items()},
                  command=build_command(profile, args.variant, args.data_path,
                                        name, args.python, args.seed))
    if args.check_data or args.execute:
        report['data'] = inspect_h5(args.data_path, profile)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.execute:
        execute(args, report)
