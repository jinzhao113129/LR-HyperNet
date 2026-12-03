"""朋友机器只读审计：回收实际配方和数据元信息，不训练、不改原文件。"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import socket

import h5py
import numpy as np
import torch


def digest(path: Path) -> str:
    """分块计算小文件或checkpoint的SHA，不扫描11GB数据。"""
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def h5_metadata(path: Path) -> dict:
    """仅读标签、mark、显式窗口和首条样本，不全量加载事件。"""
    with h5py.File(path, 'r') as source:
        labels = source['label'][:].reshape(-1)
        marks = source['mark'][:].reshape(-1)
        _, counts = np.unique(marks, return_counts=True)
        result = dict(path=str(path.resolve()), bytes=path.stat().st_size,
                      data_shape=list(source['data'].shape), keys=list(source),
                      records=len(counts), rows_per_record=dict(Counter(map(int, counts))),
                      label_counts=dict(Counter(map(int, labels))),
                      sampled_row_ranges=[source['data'][0].min(0).tolist(),
                                          source['data'][0].max(0).tolist()],
                      full_h5_sha_checked=False)
        if 'window' in source and 'variant' in source:
            window, variant = source['window'][:], source['variant'][:]
            result['window_variant_counts'] = dict(Counter(
                f'{int(w)}/{int(v)}' for w, v in zip(window, variant)))
        return result


def checkpoint_metadata(path: Path) -> dict:
    """仅输出白名单配方与形状，CPU读取，不运行模型。"""
    state = torch.load(path, map_location='cpu', weights_only=False)
    keys = ['num_point', 'epoch', 'batch_size', 'grad_accum', 'seed', 'optimizer',
            'learning_rate', 'decay_rate', 'augment', 'ema', 'patience',
            'hyperbolic_gate', 'remote_g16', 'sync_bn', 'group_norm']
    args = state.get('args') or {}
    result = dict(path=str(path.resolve()), sha256=digest(path), epoch=state.get('epoch'),
                  best_test_acc=state.get('best_test_acc'), world_size=state.get('world_size'),
                  recipe={key: args.get(key) for key in keys},
                  architecture=state.get('architecture'),
                  data_fingerprint=state.get('data_fingerprint'),
                  source_manifest_sha256=state.get('source_manifest_sha256'),
                  training_code_sha256=state.get('training_code_sha256'))
    if all(isinstance(v, int) for v in [state.get('world_size'), args.get('batch_size'), args.get('grad_accum')]):
        result['effective_batch_from_saved_recipe'] = state['world_size'] * args['batch_size'] * args['grad_accum']
    result['selected_weight_shapes'] = {k: list(v.shape) for k, v in state['net'].items()
        if hasattr(v, 'shape') and 'weight' in k and
        ('embed_dim' in k or 'classifier' in k or 'hyper_gates' in k)}
    return result


def delivery_metadata(root: Path) -> dict:
    """记录实际源码及清单，并报告快照校验情况，不替换文件。"""
    paths = ['train_ddp.py', 'common.py', 'data_io.py', 'prepare_data.py',
             'official_transforms.py', 'stage2_pipeline.py', 'source_manifest.json']
    result = {name: digest(root / name) for name in paths if (root / name).is_file()}
    manifest = json.loads((root / 'source_manifest.json').read_text(encoding='utf-8'))
    result['manifest_mismatches'] = [name for name, item in manifest.items()
        if not (root / name).is_file() or digest(root / name) != item['sha256']]
    return result


def recent_metrics(root: Path) -> list:
    """回收头尾实际batch、轮数和采样计数，避免只信固定打印的有效batch。"""
    path = root / 'metrics.jsonl'
    if not path.is_file():
        return []
    rows = path.read_text(encoding='utf-8').splitlines()
    return [json.loads(row) for row in (rows[:1] + rows[-3:])]


def main() -> None:
    """填写三个已有目录，输出新审计JSON；不需要GPU或网络。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('delivery', 'data', 'stage2-run', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage1-run', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('输出已存在，请指定新文件，不覆盖历史')
    torch.set_num_threads(2)
    manifest_path = args.data / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    records = manifest.get('records', [])
    before = digest(args.stage2_run / 'stage1_snapshot.pth')
    report = dict(host=socket.gethostname(), read_only=True, gpu_used=False,
                  delivery=delivery_metadata(args.delivery),
                  checkpoint=checkpoint_metadata(args.stage2_run / 'stage1_snapshot.pth'),
                  data_manifest_sha256=digest(manifest_path),
                  data_recipe={k: manifest.get(k) for k in ['num_points', 'seed', 'windows_ms',
                      'files', 'split_provenance', 'mark_namespace', 'augmentation_seed_strategy',
                      'transforms_sha256']},
                  raw_split_counts=dict(Counter(r['split'] for r in records)),
                  skipped_count=len(manifest.get('skipped', [])),
                  data={split: h5_metadata(args.data / (split + '.h5'))
                        for split in ('train', 'test')},
                  feature_source=json.loads((args.stage2_run / 'features/source.json').read_text()))
    if args.stage1_run:
        report['stage1_metrics_samples'] = recent_metrics(args.stage1_run)
    if before != digest(args.stage2_run / 'stage1_snapshot.pth'):
        raise RuntimeError('检查期间快照发生变化')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('只读核对完成：' + str(args.out))


if __name__ == '__main__':
    main()
