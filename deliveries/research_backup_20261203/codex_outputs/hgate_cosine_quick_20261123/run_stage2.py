"""全量Stage-1结束后，从raw last提特征、自训跨窗头并评估last。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from launch_common import BUNDLE, PACKET, file_hash, inspect_h5, require_gpu0_idle, verify_sources


def validate_completed_stage1(checkpoint: Path) -> dict:
    """只接受本全量协议跑满150轮的raw last，不把测试选best当主结果。"""
    import torch
    if checkpoint.name != 'last_checkpoint.pth':
        raise ValueError('Stage-2主口径必须用Stage-1 last_checkpoint.pth')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    args = saved.get('args', {})
    expected = dict(epoch=150, patience=0, augment=0, num_point=10240,
                    num_category=101, batch_size=16, grad_accum=2,
                    hyperbolic_gate=True)
    if int(saved.get('epoch', -1)) != 149:
        raise ValueError('Stage-1未完成150轮，拒绝提前提取')
    for key, value in expected.items():
        if args.get(key) != value:
            raise ValueError(f'Stage-1配置不一致: {key}')
    return args


def commands(checkpoint: Path, data: Path, out: Path, python: str, batch: int) -> list:
    """生成独立三阶段命令，不加载官方Stage-2头或改动原骨干权重。"""
    features, head = out/'features', out/'stage2_head'
    return [[python, str(PACKET/'stage2_extract_safe.py'), '--ckpt', str(checkpoint),
             '--data_path', str(data), '--out_dir', str(features), '--split', 'both',
             '--batch', str(batch), '--num_point', '10240', '--num_classes', '101'],
            [python, str(BUNDLE/'stage2/stage2_train.py'),
             '--train_features', str(features/'features_train.h5'),
             '--test_features', str(features/'features_test.h5'), '--out_dir', str(head),
             '--forward_mode', 'attn_concat', '--sample_mode', 'triple', '--init', 'scratch',
             '--val_ratio', '0.1', '--epochs', '100', '--batch', '128', '--lr', '0.1', '--seed', '42'],
            [python, str(BUNDLE/'stage2/stage2_eval.py'), '--features', str(features/'features_test.h5'),
             '--ckpt', str(head), '--which', 'last']]


def main() -> None:
    """默认只打印；全量数据/完成checkpoint校验后才允许显式执行。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-path', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--extract-batch', type=int, default=16)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    verify_sources()
    chain = commands(args.checkpoint.resolve(), args.data_path.resolve(),
                     args.output_root.resolve(), args.python, args.extract_batch)
    print(json.dumps(chain, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        return
    if args.output_root.exists() or not args.checkpoint.is_file():
        raise ValueError('需要存在的已完成checkpoint和全新输出目录')
    validate_completed_stage1(args.checkpoint)
    inspect_h5(args.data_path, 'full')
    require_gpu0_idle()
    initial_hash = file_hash(args.checkpoint)
    args.output_root.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', checkpoint=str(args.checkpoint), sha256=initial_hash,
                  commands=chain, raw_only=True, stage2_primary='last', inference_batch=args.extract_batch)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED='42')
    env['PYTHONPATH'] = os.pathsep.join(str(p) for p in (PACKET, BUNDLE, BUNDLE/'models', BUNDLE/'tools', BUNDLE/'stage2'))
    for i, command in enumerate(chain, 1):
        if file_hash(args.checkpoint) != initial_hash:
            raise RuntimeError('Stage-1 checkpoint在提取期间改变，拒绝混用')
        report['step'] = i
        (args.output_root/'state.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        with (args.output_root/f'step{i}.log').open('x', encoding='utf-8') as log:
            code = subprocess.call(command, cwd=args.output_root, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        if code:
            report.update(status='failed', returncode=code)
            (args.output_root/'state.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            raise SystemExit(code)
    report['status'] = 'completed'
    (args.output_root/'state.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
