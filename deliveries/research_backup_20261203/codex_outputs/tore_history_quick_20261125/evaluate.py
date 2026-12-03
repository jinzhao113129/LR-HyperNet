"""固定顺序、种子及batch，严格恢复历史组件的raw/EMA逐样本预测。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from run_quick import BUNDLE, verify_sources
from tore_data import HistoryDataset, check_cache, digest
from models.FECNet import FECNet


def restore(path: Path, weights: str) -> tuple[FECNet, dict]:
    """只接受本包冻结配置和完整权重；不忽略新增或缺失键。"""
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    saved = checkpoint.get('args', {})
    mode = saved.get('tore_mode')
    if mode not in ('history', 'control') or saved.get('num_point') != 10240:
        raise ValueError('不是本包历史快测checkpoint')
    forbidden = ('cross_space_attention', 'hyperbolic_gate', 'remote_g16', 'time_enc',
                 'kda', 'spike_time_enc', 'covariance_channel', 'density_channel')
    if any(saved.get(key, False) for key in forbidden):
        raise ValueError('不支持与其他组件混用的权重')
    model = FECNet(num_classes=saved['num_category'], use_tore_history=mode == 'history')
    state = checkpoint.get('net_ema' if weights == 'ema' else 'net')
    if not state:
        raise ValueError('缺失指定raw/EMA权重')
    model.load_state_dict(state, strict=True)
    return model.eval(), saved


def main() -> None:
    """只评估已验证缓存，按原行序保存预测/标签/mark及数据摘要。"""
    parser = argparse.ArgumentParser()
    for name in ('checkpoint', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--weights', choices=['raw', 'ema'], default='raw')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('不覆盖历史预测')
    verify_sources()
    check_cache(args.cache)
    from gpu_runtime import configure_gpu
    import os
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    gpu = configure_gpu()
    if gpu['index'] != 0:
        raise ValueError('只允许GPU0')
    model, saved = restore(args.checkpoint, args.weights)
    if saved['tore_cache_sha256'] != digest(args.cache / 'cache_manifest.json'):
        raise ValueError('评估缓存与训练不一致')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model.cuda(gpu['logical_device'])
    dataset = HistoryDataset(args.cache / 'test.h5', saved['tore_mode'])
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False)
    logits, labels = [], []
    with torch.inference_mode():
        for points, label in loader:
            result = model(points.transpose(1, 2).cuda(gpu['logical_device']))
            logits.append(result.cpu().numpy())
            labels.extend(label.tolist())
    scores = np.concatenate(logits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as output:
        np.savez(output, logits=scores, y_pred=scores.argmax(1), y_true=labels,
                 mark=dataset.marks, row=np.arange(len(dataset)), seed=42, batch=8,
                 weights=args.weights, cache_sha256=digest(args.cache / 'cache_manifest.json'))
    print(json.dumps(dict(accuracy=100 * np.mean(scores.argmax(1) == labels))))


if __name__ == '__main__':
    main()
