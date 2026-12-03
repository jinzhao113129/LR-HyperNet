"""保留服务器旧增强结果，只增加区间下界历史特征。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import h5py
import numpy as np

from matched_history import matched_augmented, QUERY_POLICY
from grid_history import attach_original, queries_from_h5
from raw_io import decode_bin, sha256

SCHEMA = 'tore_matched_cache_v1'


def validate_sources(data: Path, raw_zip: Path, records: list[dict], summary: dict) -> None:
    """检查源摘要、4530行覆盖、标签/mark及原始记录跨集合隔离。"""
    if sha256(raw_zip) != summary['raw_archive_sha256']:
        raise ValueError('原始ZIP改变')
    members = {}
    with zipfile.ZipFile(raw_zip) as archive:
        categories = sorted({n.split('/')[-2] for n in archive.namelist() if n.endswith('.bin')})
    for split, size in [('train', 3596), ('test', 934)]:
        path = data / (split + '.h5')
        if sha256(path) != summary['source_sha256'][split]:
            raise ValueError('H5源摘要不匹配')
        rows = [r for r in records if r['split'] == split]
        if sorted(r['row'] for r in rows) != list(range(size)):
            raise ValueError('来源清单缺行或重复')
        with h5py.File(path) as source:
            if source['data'].shape != (size, 10240, 4):
                raise ValueError('不是冻结轻量数据')
            for row in rows:
                if len(row['matches']) != 1 or row['time_denominator'] != 29:
                    raise ValueError('来源不是唯一完整匹配')
                match = row['matches'][0]
                if (match['matched'], match['quantum_us'], match['begin_us'], match['end_us']) != (10240, 10000, 0, 300000):
                    raise ValueError('来源窗口或量化协议不一致')
                if row['label'] != int(source['label'][row['row']]) or row['mark'] != int(source['mark'][row['row']]):
                    raise ValueError('标签或mark错位')
                member = match['member']
                if Path(member).parent.name != categories[row['label']]:
                    raise ValueError('原始类别与标签不符')
                if member in members:
                    raise ValueError('同原始文件重复或跨集合')
                members[member] = split
    if len(records) != 4530:
        raise ValueError('来源清单包含额外记录')


def verify_quantized_support(events: np.ndarray, points: np.ndarray) -> None:
    """对全部采样点再次验证10ms格/像素/极性支持，不能只依赖32锚点。"""
    queries = queries_from_h5(points)
    raw_bin = (events[:, 0] // 10000).astype(np.int64)
    raw = (((raw_bin * 240 + events[:, 1]) * 180 + events[:, 2]) * 2 + events[:, 3]).astype(np.int64)
    target = ((((queries[:, 0] // 10000) * 240 + queries[:, 1]) * 180
               + queries[:, 2]) * 2 + (points[:, 3] > 0)).astype(np.int64)
    unique = np.unique(raw)
    positions = np.searchsorted(unique, target)
    if (positions >= len(unique)).any() or not np.array_equal(unique[positions], target):
        raise ValueError('逐点来源复核失败')


def write_row(output: h5py.File, row: dict, events: np.ndarray, points: np.ndarray,
              ordinal: int, size: int, versions: int) -> np.ndarray:
    """写原样及增强块，保留原source_row；返回每个版本的历史覆盖率。"""
    coverage = []
    for version in range(versions):
        if version == 0:
            features = attach_original(events, points)
            if not np.array_equal(features[:, :4], points):
                raise ValueError('原样4通道被修改')
        else:
            recipe = row['legacy_versions'][str(version)]
            seed = 42 + row['row'] * 100 + version * 5
            features, proof = matched_augmented(events, points, recipe['rng_state'], seed,
                crop_indices=row['server_crop_indices'][str(version)], require_crop_trace=True)
            row.setdefault('causal_proofs', []).append(proof)
        if row['split'] == 'train':
            expected = row['legacy_versions'][str(version)]['sha256_4d']
            if hashlib.sha256(features[:, :4].tobytes()).hexdigest() != expected:
                raise ValueError(f'4通道与服务器真实旧增强不一致，禁止导出 {version}/{row["row"]}')
        index = ordinal + version * size
        output['data'][index] = features
        for name, value in [('label', row['label']), ('mark', row['mark']),
                            ('source_row', row['row']), ('version', version)]:
            output[name][index] = value
        coverage.append(features[:, 10:].mean(0))
    return np.asarray(coverage)


def export_split(source: h5py.File, archive: zipfile.ZipFile, rows: list[dict],
                 output_path: Path, split: str, hashes: dict) -> dict:
    """逐记录解码、重验、变换和写缓存；原始内容跨集合相同也拒绝。"""
    size, count = len(rows), source['data'].shape[1]
    versions = 4 if split == 'train' else 1
    coverage = np.zeros((versions, 6))
    started = time.perf_counter()
    with h5py.File(output_path, 'x') as output:
        output.create_dataset('data', (size * versions, count, 16), dtype='float32',
                              chunks=(1, count, 16), compression='lzf', shuffle=True)
        for name in ('label', 'mark', 'source_row', 'version'):
            output.create_dataset(name, (size * versions,), dtype='int64')
        for ordinal, row in enumerate(rows):
            member = row['matches'][0]['member']
            payload = archive.read(member)
            checksum = hashlib.sha256(payload).hexdigest()
            if checksum in hashes and hashes[checksum] != split:
                raise ValueError('原始文件内容跨train/test相同')
            hashes[checksum] = split
            events = decode_bin(payload)
            events = events[events[:, 0] < 300000]
            points = source['data'][row['row']]
            verify_quantized_support(events, points)
            coverage += write_row(output, row, events, points, ordinal, size, versions)
            if ordinal % 25 == 0 or ordinal == size - 1:
                output.flush()
                progress = dict(split=split, completed=ordinal + 1, total=size,
                    seconds=time.perf_counter() - started)
                print(json.dumps(progress), flush=True)
                (output_path.parent / 'progress.json').write_text(json.dumps(progress))
        output.attrs.update(schema=SCHEMA, completed=True, k=3, split=split,
            original_rows=size, augment=versions - 1, channels=16, query_policy=QUERY_POLICY)
    return dict(rows=size * versions, source_rows=size,
        mask_coverage_by_version=(coverage / size).tolist(), sha256=sha256(output_path),
        bytes=output_path.stat().st_size, seconds=time.perf_counter() - started,
        exact_server_4d_rows=size * versions if split == 'train' else 0,
        causal_augmented_rows=sum(len(r.get('causal_proofs', [])) for r in rows),
        min_candidate_margin_us=min((p['min_candidate_margin_us'] for r in rows
            for p in r.get('causal_proofs', [])), default=None))


def build(args: argparse.Namespace) -> dict:
    """校验来源后导出新目录；pilot永不标成可训练，失败保留partial。"""
    records = json.loads(args.records.read_text(encoding='utf-8'))
    summary = json.loads(args.summary.read_text(encoding='utf-8'))
    validate_sources(args.data, args.raw_zip, records, summary)
    recipe = json.loads(args.recipe.read_text(encoding='utf-8'))
    if recipe['train_sha256'] != summary['source_sha256']['train']:
        raise ValueError('服务器参考配方不是同一份H5')
    if recipe['augment_sha256'] != sha256(Path(__file__).parent / 'bundle/augment_data.py'):
        raise ValueError('旧增强源码不一致')
    if len(recipe['records']) != 14384:
        raise ValueError('服务器参考增强配方不完整')
    with h5py.File(args.crop_trace) as crop_source:
        if not crop_source.attrs.get('completed') or crop_source.attrs['recipe_sha256'] != sha256(args.recipe):
            raise ValueError('服务器裁剪轨迹不完整或配方不一致')
        for row in records:
            if row['split'] == 'train':
                row['legacy_versions'] = {str(v): recipe['records'][f'{v}/{row["row"]}'] for v in range(4)}
                row['server_crop_indices'] = {}
                for version in (1, 2, 3):
                    size = int(crop_source['crop_count'][version - 1, row['row']])
                    selected = crop_source['crop_indices'][version - 1, row['row'], :size]
                    row['server_crop_indices'][str(version)] = selected if size else None
    count = 4 * 3596 + 934 if not args.pilot_per_split else 5 * args.pilot_per_split
    if shutil.disk_usage(args.output.parent).free < count * 10240 * 16 * 4 + 2**30:
        raise RuntimeError('磁盘余量不足，未开始导出')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=SCHEMA, ready=False, query_policy=QUERY_POLICY, k=3, augment=3,
        source_sha256=summary['source_sha256'], raw_archive_sha256=summary['raw_archive_sha256'],
        record_sources_sha256=sha256(args.records), recovery_summary_sha256=sha256(args.summary),
        augmentation='legacy_exact_3versions_v1', legacy_recipe_sha256=sha256(args.recipe), crop_trace_sha256=sha256(args.crop_trace), pilot_per_split=args.pilot_per_split, splits={})
    hashes = {}
    with zipfile.ZipFile(args.raw_zip) as archive:
        for split in ('train', 'test'):
            rows = sorted([r for r in records if r['split'] == split], key=lambda r: r['row'])
            rows = rows[:args.pilot_per_split or None]
            partial = args.output / (split + '.partial.h5')
            with h5py.File(args.data / (split + '.h5')) as source:
                report['splits'][split] = export_split(source, archive, rows, partial, split, hashes)
            partial.rename(args.output / (split + '.h5'))
    validate_sources(args.data, args.raw_zip, records, summary)
    report['ready'] = args.pilot_per_split == 0
    (args.output / 'cache_manifest.json').write_text(json.dumps(report, ensure_ascii=False,
                                                              indent=2), encoding='utf-8')
    return report


def main() -> None:
    """显式传入数据/恢复表/新目录；不启动训练，不覆盖旧缓存。"""
    parser = argparse.ArgumentParser()
    for name in ('data', 'raw-zip', 'records', 'summary', 'recipe', 'crop-trace', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--pilot-per-split', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.pilot_per_split < 0:
        parser.error('输出已存在或pilot数量不合法')
    try:
        report = build(args)
    except Exception as error:
        if args.output.exists():
            (args.output / 'failure.json').write_text(json.dumps(dict(error=repr(error))))
        raise
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
