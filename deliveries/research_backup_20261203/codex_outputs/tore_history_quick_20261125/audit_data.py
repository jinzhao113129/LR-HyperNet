"""只读检查H5时间量化和原始记录对应，不把候选匹配冒充确定映射。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np

from raw_io import read_member, sha256


def cell_keys(time: np.ndarray, x: np.ndarray, y: np.ndarray,
              polarity: np.ndarray) -> np.ndarray:
    """将毫秒时间及像素/极性编码为无碰撞整数键。"""
    return (((time.astype(np.int64) * 240 + x.astype(np.int64)) * 180
             + y.astype(np.int64)) * 2 + polarity.astype(np.int64))


def match_window(events: np.ndarray, points: np.ndarray,
                 begin_ms: int) -> dict:
    """仅诊断30ms量化假设；统计逐点支持率及一对多歧义，不挑选原始事件。"""
    milliseconds = (events[:, 0] // 1000).astype(np.int64)
    keep = (milliseconds >= begin_ms) & (milliseconds < begin_ms + 30)
    raw = events[keep]
    keys = cell_keys(milliseconds[keep] - begin_ms, raw[:, 1], raw[:, 2], raw[:, 3])
    unique, counts = np.unique(keys, return_counts=True)
    query = cell_keys(np.rint(points[:, 0] * 29), np.rint(points[:, 1] * 240),
                      np.rint(points[:, 2] * 180), points[:, 3] > 0)
    positions = np.searchsorted(unique, query)
    valid = positions < len(unique)
    if len(unique):
        safe = np.minimum(positions, len(unique) - 1)
        valid &= unique[safe] == query
        multiplicity = np.where(valid, counts[safe], 0)
    else:
        multiplicity = np.zeros(len(query), dtype=np.int64)
    return dict(begin_ms=begin_ms, matched=int(valid.sum()),
                total=len(query), ambiguous=int((multiplicity > 1).sum()),
                max_multiplicity=int(multiplicity.max(initial=0)))


def probe_record(archive: Path, points: np.ndarray, label: int,
                 limit: int = 0) -> dict:
    """试探排序类别与30ms窗口假设；完整支持仍需唯一性和来源清单验证。"""
    best: list[dict] = []
    with zipfile.ZipFile(archive) as source:
        names = [n for n in source.namelist() if n.endswith('.bin')]
        categories = sorted({n.split('/')[-2] for n in names})
        category = categories[label]
        members = sorted(n for n in names if n.split('/')[-2] == category)
        for member in members[:limit or None]:
            events = read_member(source, member)
            for begin in (35, 135, 235):
                row = match_window(events, points, begin)
                row['member'] = member
                best.append(row)
        best = sorted(best, key=lambda r: r['matched'], reverse=True)[:5]
    return dict(category_hypothesis=category, tested_members=min(limit or len(members),
                len(members)), windows_hypothesis='35/135/235ms, 30ms, quantized 1ms',
                best_candidates=best, mapping_verified=False)


def audit(data: Path, archive: Path, output: Path, limit: int) -> dict:
    """检查全部记录的标识和首条时间栅格，保存阻塞状态而非伪造映射。"""
    report = dict(status='blocked_pending_exact_provenance', splits={})
    for split in ('train', 'test'):
        path = data / (split + '.h5')
        with h5py.File(path) as source:
            points = source['data'][0]
            times = np.unique(points[:, 0])
            report['splits'][split] = dict(shape=list(source['data'].shape),
                sha256=sha256(path), unique_marks=len(np.unique(source['mark'][:])),
                first_row_unique_times=len(times), first_times=times[:12].tolist(),
                grid_29_max_error=float(np.max(np.abs(times * 29 - np.rint(times * 29)))))
            if split == 'train':
                report['first_record_probe'] = probe_record(archive, points,
                    int(np.asarray(source['label'][0]).item()), limit)
    report['raw_archive_sha256'] = sha256(archive)
    report['blockers'] = ['缺少逐记录原始成员、精确窗口与原始事件索引清单',
        'H5量化时间无法直接反推微秒历史；一对多匹配不得任意取首项',
        '300ms单窗说法尚未由此数据证实；本工具只检验30ms候选假设']
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main() -> None:
    """解析只读数据位置和新报告路径，已有报告不覆盖。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--raw-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe-members', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.probe_members < 0:
        parser.error('输出已存在或候选文件上限不合法')
    result = audit(args.data, args.raw_zip, args.output, args.probe_members)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
