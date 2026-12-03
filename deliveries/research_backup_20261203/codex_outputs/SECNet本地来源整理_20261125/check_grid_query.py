"""CPU可行性检查：以已知时间格起点查询TORE，不猜当前事件微秒索引。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tore_history_quick_20261125'))
from history import HIGH, LOW
from raw_io import read_member


def query_grid(events: np.ndarray, queries: np.ndarray) -> tuple[np.ndarray, int]:
    """对[t_query_us,x,y]查询严格早于该时刻的双极性历史，返回12维编码。"""
    if (np.diff(events[:, 0]) < 0).any():
        raise ValueError('输入事件必须稳定时间排序')
    result = np.zeros((len(queries), 12), dtype=np.float32)
    result[:, :6] = 1
    queues = {}
    index, violations = 0, 0
    for row in np.argsort(queries[:, 0], kind='stable'):
        time, x, y = queries[row]
        while index < len(events) and events[index, 0] < time:
            event = events[index]
            key = tuple(event[1:])
            queues.setdefault(key, []).append(event[0])
            queues[key] = queues[key][-3:]
            index += 1
        for sign in (0, 1):
            for rank, past in enumerate(reversed(queues.get((x, y, sign), []))):
                slot = sign * 3 + rank
                violations += int(past >= time)
                value = np.clip(np.log1p(time - past), LOW, HIGH)
                result[row, slot] = (value - LOW) / (HIGH - LOW)
                result[row, 6 + slot] = 1
    return result, violations


def main() -> None:
    """检查真实第0行与合成因果边界，不导出完整训练缓存或修改旧包。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--raw-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('不覆盖已有CPU结果')
    with h5py.File(args.data / 'train.h5') as source:
        points = source['data'][0]
    with zipfile.ZipFile(args.raw_zip) as source:
        raw = read_member(source, 'Caltech101/airplanes/image_0217.bin')
    raw = raw[raw[:, 0] < 300000]
    queries = np.column_stack([np.rint(points[:, 0] * 29) * 10000,
                              np.rint(points[:, 1] * 240), np.rint(points[:, 2] * 180)])
    features, violations = query_grid(raw, queries)
    toy = np.array([[5984, 22, 53, 1], [6014, 22, 53, 1], [10000, 22, 53, 1]])
    a, _ = query_grid(toy, np.array([[0, 22, 53], [10000, 22, 53]]))
    b, _ = query_grid(toy[:2], np.array([[0, 22, 53], [10000, 22, 53]]))
    assert a[0, 6:].sum() == 0 and a[1, 6:].sum() == 2
    assert np.array_equal(a, b)
    report = dict(scope='one_record_CPU_feasibility_only', rows=1, points=len(points),
        definition='strictly before quantized bin start; no current-event microsecond identity',
        shape=list(features.shape), finite=bool(np.isfinite(features).all()),
        future_or_equal_timestamp_violations=violations,
        any_history_fraction=float(np.mean(features[:, 6:].sum(1) > 0)),
        slot_coverage=features[:, 6:].mean(0).tolist(),
        synthetic_boundary_test=True, training_started=False,
        augmentation_consistency_verified=False)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
