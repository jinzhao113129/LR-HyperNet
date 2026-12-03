"""严格恢复跨空间组件的单窗raw/EMA推理入口，不默默过滤缺失权重。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from launch_common import BUNDLE, verify_sources, file_hash


def restore(path: Path, weights: str) -> tuple:
    """按checkpoint args重建，缺失cross-space权重或配置时立即报错。"""
    verify_sources()
    for folder in (BUNDLE, BUNDLE / 'models', BUNDLE / 'tools'):
        sys.path.insert(0, str(folder))
    from extract_preds import build_model
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    args = checkpoint.get('args')
    if not isinstance(args, dict):
        raise ValueError('需要本包训练器保存的args，不使用日志猜测配置')
    state = checkpoint.get('net_ema' if weights == 'ema' else 'net')
    if not state:
        raise ValueError(f'缺少{weights}权重')
    has_component = any(k.startswith('cross_space_block.') for k in state)
    if has_component != bool(args.get('cross_space_attention', False)):
        raise ValueError('cross_space_attention开关与权重不一致')
    has_readout = any(k.startswith('global_readout.') for k in state)
    if has_readout != (args.get('global_readout', 'off') != 'off'):
        raise ValueError('global_readout开关与权重不一致')
    model, _ = build_model(dict(args), args['num_category'])
    model.load_state_dict(state, strict=True)
    return model.eval(), args


def main() -> None:
    """固定推理种子，保存逐样本预测；只在指定GPU0上评估。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', choices=['raw', 'ema'], default='raw')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('输出已存在，不覆盖预测')
    if args.batch < 1:
        parser.error('batch必须为正')
    from gpu_runtime import configure_gpu
    gpu = configure_gpu()
    torch.cuda.set_device(gpu['logical_device'])
    model, saved = restore(args.checkpoint, args.weights)
    if not torch.cuda.is_available():
        raise RuntimeError('服务器评估需要GPU0；CPU接线验证由单测完成')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    import h5py
    model.cuda()
    predictions = []
    with h5py.File(args.data / 'test.h5', 'r') as source, torch.no_grad():
        labels = source['label'][:].reshape(-1)
        if source['data'].shape[1:] != (saved['num_point'], 4):
            raise ValueError('测试数据形状不符合checkpoint')
        for i in range(0, len(labels), args.batch):
            data = torch.from_numpy(source['data'][i:i + args.batch]).float().transpose(1, 2).cuda()
            predictions.extend(model(data).argmax(-1).cpu().tolist())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as target:
        np.savez(target, y_true=labels, y_pred=predictions, seed=args.seed,
                 batch=args.batch, weights=args.weights, gpu_uuid=gpu["uuid"],
                 data_sha256=file_hash(args.data / "test.h5"),
                 accuracy=100 * np.mean(labels == predictions))
    print(json.dumps(dict(accuracy=100 * np.mean(labels == predictions), samples=len(labels))))


if __name__ == '__main__':
    main()
