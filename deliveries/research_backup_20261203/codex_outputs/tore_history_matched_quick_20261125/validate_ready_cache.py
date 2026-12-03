"""对已完成特征缓存做全量磁盘回读，不以写入前摘要代替最终验收。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from run_quick import verify_sources
from tore_data import check_cache, digest


def validate(cache: Path, data: Path, recipe_path: Path) -> dict:
    """回读全部15318条，验证原样/增强4通道、标识、历史数值与完整摘要。"""
    manifest = check_cache(cache)
    recipe = json.loads(recipe_path.read_text(encoding='utf-8'))
    if digest(recipe_path) != manifest['legacy_recipe_sha256']:
        raise ValueError('服务器参考配方与缓存不一致')
    counts = {}
    coverage = {}
    for split, versions in [('train', 4), ('test', 1)]:
        if digest(data / (split + '.h5')) != manifest['source_sha256'][split]:
            raise ValueError('来源H5改变')
        any_history = np.zeros(versions, dtype=np.int64)
        with h5py.File(cache / (split + '.h5')) as source, h5py.File(data / (split + '.h5')) as old:
            size = len(old['label'])
            for index in range(size * versions):
                version, row = divmod(index, size)
                points = source['data'][index]
                if not np.isfinite(points).all() or not np.isin(points[:, 10:], [0, 1]).all():
                    raise ValueError('非有限数据或非法mask')
                if (points[:, 4:10] < 0).any() or (points[:, 4:10] > 1).any():
                    raise ValueError('历史年龄越界')
                if version == 0 and not np.array_equal(points[:, :4], old['data'][row]):
                    raise ValueError('原样4通道改变')
                if split == 'train':
                    actual = hashlib.sha256(points[:, :4].tobytes()).hexdigest()
                    if actual != recipe['records'][f'{version}/{row}']['sha256_4d']:
                        raise ValueError(f'服务器输入不一致 {version}/{row}')
                for key in ('label', 'mark'):
                    if int(source[key][index]) != int(old[key][row]):
                        raise ValueError('标签或mark改变')
                any_history[version] += (points[:, 10:].sum(1) > 0).sum()
            counts[split] = size * versions
            coverage[split] = (any_history / (size * 10240)).tolist()
    return dict(passed=True, rows_checked=counts, original_four_channels_unchanged=True,
                all_14384_training_rows_match_server=True, any_history_fraction=coverage,
                query_policy=manifest['query_policy'],
                cache_manifest_sha256=digest(cache / 'cache_manifest.json'),
                gpu_checked=False, training_started=False)


def main() -> None:
    """全量回读只用CPU；已有验收报告不覆盖。"""
    parser = argparse.ArgumentParser()
    for name in ('cache', 'data', 'recipe', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('不覆盖旧验收报告')
    verify_sources()
    report = validate(args.cache, args.data, args.recipe)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
