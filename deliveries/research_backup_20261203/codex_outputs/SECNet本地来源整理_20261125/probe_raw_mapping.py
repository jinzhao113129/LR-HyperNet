"""只读测试轻量H5与原始事件的时间量化、类别和窗口假设。"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

import h5py
import numpy as np

TOOLS = Path(__file__).resolve().parent.parent / 'tore_history_quick_20261125'
sys.path.insert(0, str(TOOLS))
from raw_io import read_member, sha256


def keys(t: np.ndarray, x: np.ndarray, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """将时间格、像素及极性编码，不读取分类损失或模型。"""
    return (((t.astype(np.int64) * 240 + x.astype(np.int64)) * 180
             + y.astype(np.int64)) * 2 + p.astype(np.int64))


def score(events: np.ndarray, query: np.ndarray, quantum: int,
          begin: int, end: int) -> dict:
    """比较指定物理窗口和时间量化假设，统计支持率与重复原始事件。"""
    select = (events[:, 0] >= begin) & (events[:, 0] < end)
    raw = events[select]
    t = raw[:, 0] // quantum - begin // quantum
    raw_keys = keys(t, raw[:, 1], raw[:, 2], raw[:, 3])
    unique, counts = np.unique(raw_keys, return_counts=True)
    positions = np.searchsorted(unique, query)
    if not len(unique):
        return dict(matched=0, ambiguous=0, max_multiplicity=0)
    safe = np.minimum(positions, len(unique) - 1)
    matched = (positions < len(unique)) & (unique[safe] == query)
    multiplicity = np.where(matched, counts[safe], 0)
    return dict(matched=int(matched.sum()), ambiguous=int((multiplicity > 1).sum()),
                max_multiplicity=int(multiplicity.max(initial=0)))


def hypotheses(categories: list[str], label: int) -> dict:
    """列出可检验目录顺序，标签映射仍需用数据验证。"""
    orderings = dict(sorted=sorted(categories),
                     casefold=sorted(categories, key=str.casefold),
                     zip_encounter=categories)
    return {name: order[label] for name, order in orderings.items()}


def probe(data: Path, archive: Path, row: int, split: str) -> dict:
    """测试首条或指定记录，完整结果保存新文件，不生成训练映射。"""
    with h5py.File(data / (split + '.h5')) as source:
        points = source['data'][row]
        label = int(source['label'][row])
        mark = int(source['mark'][row])
    bins = len(np.unique(points[:, 0]))
    query = keys(np.rint(points[:, 0] * (bins - 1)),
        np.rint(points[:, 1] * 240), np.rint(points[:, 2] * 180), points[:, 3] > 0)
    output = dict(split=split, row=row, label=label, mark=mark,
                  unique_time_values=bins, h5_sha256=sha256(data / (split + '.h5')))
    results = []
    with zipfile.ZipFile(archive) as source:
        names = [n for n in source.namelist() if n.endswith('.bin')]
        categories = list(dict.fromkeys(n.split('/')[-2] for n in names))
        guessed = hypotheses(categories, label)
        output['category_hypotheses'] = guessed
        for category in sorted(set(guessed.values())):
            members = [n for n in names if n.split('/')[-2] == category]
            for member in members:
                events = read_member(source, member)
                windows = [(10000, 0, 300000), (1000, 35000, 65000),
                           (1000, 135000, 165000), (1000, 235000, 265000)]
                for quantum, begin, end in windows:
                    result = score(events, query, quantum, begin, end)
                    result.update(member=member, quantum_us=quantum, begin_us=begin, end_us=end)
                    results.append(result)
        output['tested_members'] = len(set(r['member'] for r in results))
    output['best_candidates'] = sorted(results, key=lambda r: r['matched'], reverse=True)[:12]
    output['complete_match_count'] = sum(r['matched'] == len(query) for r in results)
    output['total_points'] = len(query)
    output['raw_archive_sha256'] = sha256(archive)
    return output


def main() -> None:
    """指定本地来源及新输出路径，不覆盖已有诊断。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--raw-zip', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'test'], default='train')
    parser.add_argument('--row', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('不覆盖已有结果')
    result = probe(args.data, args.raw_zip, args.row, args.split)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
