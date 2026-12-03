"""流式扫描原始ZIP，为现有H5恢复记录来源；不猜微秒事件索引。"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import zipfile

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tore_history_quick_20261125'))
from raw_io import read_member, sha256
from probe_raw_mapping import keys


def query_for(points: np.ndarray) -> tuple[np.ndarray, int]:
    """验证像素/极性/时间格，推断归一化整数分母但不假定物理单位。"""
    if not np.isfinite(points).all() or not np.isin(points[:, 3], [-1, 1]).all():
        raise ValueError('H5含非法数值或极性')
    errors = [np.max(np.abs(points[:, 0] * d - np.rint(points[:, 0] * d)))
              for d in range(1, 41)]
    candidates = [i + 1 for i, error in enumerate(errors) if error <= 3e-5]
    if not candidates:
        raise ValueError('无法识别离散时间格')
    denominator = min(candidates)
    x, y = np.rint(points[:, 1] * 240), np.rint(points[:, 2] * 180)
    if max(np.max(np.abs(points[:, 1] - x / 240)),
           np.max(np.abs(points[:, 2] - y / 180))) > 2e-6:
        raise ValueError('H5坐标不符合240x180像素归一化')
    return keys(np.rint(points[:, 0] * denominator), x, y, points[:, 3] > 0), denominator


def category_records(sources: dict, label: int, results: dict) -> list[dict]:
    """只在当前类别保留查询数组，限制内存；异常单列，不自动套29分母。"""
    rows = []
    for split, source in sources.items():
        labels = source['label'][:].reshape(-1)
        for index in np.flatnonzero(labels == label):
            key = f'{split}/{index}'
            report = dict(split=split, row=int(index), label=label,
                          mark=int(source['mark'][index]), matches=[])
            results[key] = report
            try:
                query, denominator = query_for(source['data'][index])
            except ValueError as error:
                report['error'] = str(error)
                continue
            report['time_denominator'] = denominator
            unique = np.unique(query)
            anchor_ids = np.linspace(0, len(unique) - 1, min(32, len(unique)), dtype=int)
            rows.append(dict(key=key, query=query, anchors=unique[anchor_ids]))
    return rows


def check_member(events: np.ndarray, member: str, rows: list[dict],
                 results: dict) -> int:
    """先用32个锚点排除，再对剩余记录检查全部10240点与微秒歧义。"""
    raw = events[(events[:, 0] >= 0) & (events[:, 0] < 300000)]
    packed = keys(raw[:, 0] // 10000, raw[:, 1], raw[:, 2], raw[:, 3])
    unique, counts = np.unique(packed, return_counts=True)
    if not len(unique):
        return 0
    found = 0
    for row in rows:
        pos = np.searchsorted(unique, row['anchors'])
        if (pos >= len(unique)).any() or not np.array_equal(unique[pos], row['anchors']):
            continue
        positions = np.searchsorted(unique, row['query'])
        if (positions >= len(unique)).any() or not np.array_equal(unique[positions], row['query']):
            continue
        multiplicity = counts[positions]
        results[row['key']]['matches'].append(dict(member=member,
            matched=len(positions), ambiguous=int((multiplicity > 1).sum()),
            max_multiplicity=int(multiplicity.max()),
            quantum_us=10000, begin_us=0, end_us=300000))
        found += 1
    return found


def run(data: Path, raw_zip: Path, output: Path) -> dict:
    """逐类别扫描全部8709原始文件，保留所有完整匹配而非只取第一名。"""
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    started = time.monotonic()
    with h5py.File(data / 'train.h5') as train, h5py.File(data / 'test.h5') as test:
        with zipfile.ZipFile(raw_zip) as archive:
            names = [n for n in archive.namelist() if n.endswith('.bin')]
            categories = sorted({n.split('/')[-2] for n in names})
            for label, category in enumerate(categories):
                rows = category_records(dict(train=train, test=test), label, results)
                for member in (n for n in names if n.split('/')[-2] == category):
                    check_member(read_member(archive, member), member, rows, results)
                progress = dict(label=label, category=category, records=len(rows),
                    uniquely_matched=sum(len(r['matches']) == 1 for r in results.values()),
                    elapsed_seconds=time.monotonic() - started)
                print(json.dumps(progress), flush=True)
                (output / 'progress.json').write_text(json.dumps(progress), encoding='utf-8')
    rows = list(results.values())
    matches = [r for r in rows if len(r['matches']) == 1]
    train_names = {r['matches'][0]['member'] for r in matches if r['split'] == 'train'}
    test_names = {r['matches'][0]['member'] for r in matches if r['split'] == 'test'}
    report = dict(hypothesis='sorted categories; t in [0,300ms), quantized 10ms; pixel /240,/180',
        candidate_search_scope='all raw files within the label-matched category',
        records=len(rows), unique=len(matches), missing=sum(not r['matches'] for r in rows),
        multiple=sum(len(r['matches']) > 1 for r in rows),
        matched_points=sum(r['matches'][0]['matched'] for r in matches),
        ambiguous_points=sum(r['matches'][0]['ambiguous'] for r in matches),
        cross_split_members=sorted(train_names & test_names),
        time_denominators=dict(Counter(r.get('time_denominator') for r in rows)),
        seconds=time.monotonic() - started, microsecond_indices_recovered=False,
        source_sha256={split: sha256(data / (split + '.h5')) for split in ('train', 'test')},
        raw_archive_sha256=sha256(raw_zip))
    (output / 'record_sources.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main() -> None:
    """从显式本地路径执行只读恢复，新结果不覆盖旧诊断。"""
    parser = argparse.ArgumentParser()
    for key in ('data', 'raw-zip', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.raw_zip, args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
