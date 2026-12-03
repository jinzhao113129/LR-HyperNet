"""经精确来源清单校验后逐条生成历史缓存；缺映射或歧义时拒绝运行。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np

from augmentation import augmented_sample
from history import normalize_points, sample_with_history
from raw_io import read_member, sha256


def require_unique_match(events: np.ndarray, ids: np.ndarray,
                         origin: float, scale: float, quantum: float) -> None:
    """对事后恢复索引检查全部原始事件，量化后一对多即拒绝。"""
    time = events[:, 0].astype(float)
    if quantum:
        time = np.floor(time / quantum) * quantum
    time = (time - origin) / scale
    groups: dict[tuple, list[float]] = {}
    for index, event in enumerate(events):
        groups.setdefault(tuple(event[1:]), []).append(time[index])
    tables = {key: np.sort(value) for key, value in groups.items()}
    for index in np.unique(ids):
        values = tables[tuple(events[index, 1:])]
        low = np.searchsorted(values, time[index] - 4e-6, side='left')
        high = np.searchsorted(values, time[index] + 4e-6, side='right')
        if high - low != 1:
            raise ValueError('事后匹配存在一对多，不能任意挑选微秒事件')


def validate_manifest(manifest: dict, sources: dict, strict: bool = True) -> None:
    """校验逐行覆盖、标签/mark及原始成员跨集合隔离；测试可使用小样本。"""
    if manifest.get('schema') != 'tore_exact_provenance_v1':
        raise ValueError('需要tore_exact_provenance_v1来源清单，不从mark猜文件')
    category_map = manifest.get('category_to_label', {})
    if strict and sorted(category_map.values()) != list(range(101)):
        raise ValueError('需要核实的101类类别映射，不默认使用目录排序')
    members: dict[str, str] = {}
    for split, expected in [('train', 3596), ('test', 934)]:
        rows = [r for r in manifest['records'] if r['split'] == split]
        source = sources[split]
        size = len(source['label'])
        if strict and (size != expected or source['data'].shape[1:] != (10240, 4)):
            raise ValueError('不是冻结3596/934、10240点协议')
        if sorted(r['row'] for r in rows) != list(range(size)):
            raise ValueError('清单缺行、重复行或行索引越界')
        if sha256(Path(source.filename)) != manifest['source_sha256'][split]:
            raise ValueError('源H5摘要不匹配')
        for row in rows:
            index = row['row']
            if row['label'] != int(np.asarray(source['label'][index]).item()):
                raise ValueError('类别与H5不一致')
            if row['mark'] != int(np.asarray(source['mark'][index]).item()):
                raise ValueError('mark与H5不一致')
            if strict and category_map.get(Path(row['raw_member']).parent.name) != row['label']:
                raise ValueError('原始类别目录与标签映射不一致')
            for key in (row['raw_member'], row['raw_sha256']):
                if key in members and members[key] != split:
                    raise ValueError('原始记录跨train/test泄漏')
                members[key] = split
    if any(r['split'] not in sources for r in manifest['records']):
        raise ValueError('未知数据集合')


def matched_record(row: dict, source: h5py.File, archive: zipfile.ZipFile,
                   manifest_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """核验精确事件索引及归一化对应；不接受手工猜测、量化首匹配。"""
    kind = row.get('index_provenance')
    if kind not in ('recorded_at_sampling', 'uniquely_verified'):
        raise ValueError('缺少可验证的原始索引来源；不接受量化时间的任意匹配')
    raw = read_member(archive, row['raw_member'], row['raw_sha256'])
    start, stop = row['window_start_index'], row['window_stop_index']
    if not 0 <= start < stop <= len(raw):
        raise ValueError('真实窗口边界无效')
    events = raw[start:stop]
    index_path = manifest_dir / row['event_ids_file']
    if sha256(index_path) != row['event_ids_sha256']:
        raise ValueError('原始事件索引文件SHA不匹配')
    ids = np.load(index_path, allow_pickle=False)
    if ids.dtype.kind not in 'iu' or ids.shape != (source['data'].shape[1],):
        raise ValueError('原始事件索引必须恰好对应全部采样点')
    if (ids < 0).any() or (ids >= len(events)).any():
        raise ValueError('窗口内原始索引越界')
    points = source['data'][row['row']]
    expected = normalize_points(events[ids], row['time_origin_us'],
                                row['time_scale_us'], row['time_quantum_us'])
    if not np.allclose(points, expected, rtol=0, atol=2e-6):
        raise ValueError('H5与原始事件不能逐点对齐，拒绝导出')
    if kind == 'uniquely_verified':
        require_unique_match(events, ids, row['time_origin_us'],
                             row['time_scale_us'], row['time_quantum_us'])
    return events, ids, points


def write_split(path: Path, split: str, rows: list[dict], source: h5py.File,
                archive: zipfile.ZipFile, directory: Path) -> dict:
    """按原样+3增强块逐条写H5，不堆积整个数据集。"""
    size, count = source['data'].shape[:2]
    versions = 4 if split == 'train' else 1
    coverage = np.zeros(6, dtype=np.int64)
    total = 0
    with h5py.File(path, 'x') as output:
        data = output.create_dataset('data', (size * versions, count, 16),
                                     dtype='float32', chunks=(1, count, 16))
        for key in ('label', 'mark', 'source_row', 'version'):
            output.create_dataset(key, (size * versions,), dtype='int64')
        for row in sorted(rows, key=lambda r: r['row']):
            events, ids, points = matched_record(row, source, archive, directory)
            for version in range(versions):
                index = row['row'] + version * size
                if version == 0:
                    features = sample_with_history(events, ids, points)
                else:
                    seed = np.random.SeedSequence([42, row['row'], version])
                    features, _ = augmented_sample(events, seed, count)
                data[index] = features
                for key, value in [('label', row['label']), ('mark', row['mark']),
                                   ('source_row', row['row']), ('version', version)]:
                    output[key][index] = value
                coverage += features[:, 10:16].sum(0).astype(np.int64)
                total += count
        output.attrs.update(schema='tore_cache_v1', completed=True, k=3,
                            split=split, original_rows=size, augment=versions - 1,
                            augmentation='raw_aware_v1', channels=16)
    return dict(rows=size * versions, mask_coverage=(coverage / total).tolist(),
                sha256=sha256(path), bytes=path.stat().st_size)


def build(data: Path, raw_zip: Path, manifest_path: Path, output: Path) -> dict:
    """完整校验清单后写新目录；异常保留partial文件，绝不标记可训练。"""
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=False)
    with h5py.File(data / 'train.h5') as train, h5py.File(data / 'test.h5') as test:
        sources = dict(train=train, test=test)
        validate_manifest(manifest, sources)
        if sha256(raw_zip) != manifest['raw_archive_sha256']:
            raise ValueError('原始压缩包摘要不匹配')
        report = dict(schema='tore_cache_v1', ready=False, k=3, augment=3,
            provenance_sha256=sha256(manifest_path), source_sha256=manifest['source_sha256'],
            raw_archive_sha256=manifest['raw_archive_sha256'], splits={})
        with zipfile.ZipFile(raw_zip) as archive:
            for split in sources:
                partial = output / (split + '.partial.h5')
                rows = [r for r in manifest['records'] if r['split'] == split]
                report['splits'][split] = write_split(partial, split, rows,
                    sources[split], archive, manifest_path.parent)
                partial.rename(output / (split + '.h5'))
        report['ready'] = True
        (output / 'cache_manifest.json').write_text(json.dumps(report,
            ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main() -> None:
    """导出真实特征缓存；失败明确非零退出并保存原因。"""
    parser = argparse.ArgumentParser()
    for name in ('data', 'raw-zip', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('输出目录已存在，不覆盖')
    try:
        result = build(args.data, args.raw_zip, args.manifest, args.output)
    except Exception as error:
        if args.output.is_dir():
            (args.output / 'failure.json').write_text(json.dumps(dict(error=str(error)),
                ensure_ascii=False), encoding='utf-8')
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
