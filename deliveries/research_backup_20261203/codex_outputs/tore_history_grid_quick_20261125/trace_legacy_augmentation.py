"""只追踪旧增强的采样点来源；不改变4维输入，不生成训练历史。"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'bundle'))
from augment_data import augment_sample


def augment_with_trace(points: np.ndarray, rng: np.random.Generator) -> tuple:
    """调用旧增强本身，通过旁路ID追踪裁剪/丢弃/补点，保留随机流。"""
    if points.ndim != 2 or points.shape[1] != 4 or points.dtype != np.float32:
        raise ValueError('要求原float32[N,4]输入')
    before = copy.deepcopy(rng.bit_generator.state)
    probe = np.random.default_rng()
    probe.bit_generator.state = copy.deepcopy(before)
    operations = probe.choice(5, size=probe.integers(2, 4), replace=False).tolist()
    count = len(points)
    ids = np.arange(count, dtype=np.float32)[:, None]
    extended = np.concatenate([points, ids], axis=1)
    augmented = augment_sample(extended, rng)
    if len(augmented) != count:
        picked = rng.choice(len(augmented), count, replace=len(augmented) < count)
        augmented = augmented[picked]
    trace = dict(operations=operations, rng_before=before,
                 rng_after=copy.deepcopy(rng.bit_generator.state))
    return augmented[:, :4].copy(), augmented[:, 4].astype(np.int64), trace


def audit_real_data(path: Path, sample_count: int = 6) -> dict:
    """按旧增强循环顺序与完整原函数对照，只读取少量真实样本做CPU验证。"""
    import h5py
    from augment_data import augment_train_data
    with h5py.File(path) as source:
        points = source['data'][:sample_count]
        labels = source['label'][:sample_count]
        marks = source['mark'][:sample_count]
    expected, expected_labels, expected_marks = augment_train_data(
        points.copy(), labels.copy(), marks.copy(), n_versions=3)
    rng = np.random.default_rng(42)
    observed = [points.copy()]
    operations = set()
    for _ in range(3):
        block = []
        for row in points:
            augmented, ids, trace = augment_with_trace(row, rng)
            if not np.array_equal(augmented[:, 1:3], row[ids, 1:3]):
                raise AssertionError('空间坐标与来源ID错位')
            operations.update(trace['operations'])
            block.append(augmented)
        observed.append(np.asarray(block))
    same = np.array_equal(np.concatenate(observed), expected)
    if not same:
        raise AssertionError('旧增强4维输入不一致')
    return dict(real_samples=sample_count, versions=3, rows_compared=len(expected),
        points_per_row=points.shape[1], all_four_channels_bitwise_equal=same,
        labels_equal=bool(np.array_equal(expected_labels, np.tile(labels, 4))),
        marks_equal=bool(np.array_equal(expected_marks, np.tile(marks, 4))),
        operator_ids_covered=sorted(operations), history_features_generated=False)


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('不覆盖旧核对结果')
    result = audit_real_data(args.train)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
