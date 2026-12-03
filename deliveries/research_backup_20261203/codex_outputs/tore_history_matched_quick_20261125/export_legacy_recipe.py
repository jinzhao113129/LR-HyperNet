"""只用CPU导出在跑训练器旧增强的逐行RNG与结果摘要，不修改训练。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import platform

import h5py
import numpy as np


def digest(path: Path) -> str:
    """分块读取摘要，避免加载整个H5。"""
    value = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def export(data: Path, augment_file: Path) -> dict:
    """严格按旧全局rng42、版本外循环/记录内循环生成实际4维摘要。"""
    spec = importlib.util.spec_from_file_location('frozen_augment', augment_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = dict(schema='legacy_augmentation_recipe_v1', numpy=np.__version__,
        machine=platform.machine(), seed=42, augment_sha256=digest(augment_file),
        train_sha256=digest(data), records={})
    rng = np.random.default_rng(42)
    with h5py.File(data) as source:
        count, points, channels = source['data'].shape
        if (count, points, channels) != (3596, 10240, 4):
            raise ValueError('不是当前在跑训练使用的3596条数据')
        for row in range(count):
            raw = source['data'][row]
            result['records'][f'0/{row}'] = dict(sha256_4d=hashlib.sha256(raw.tobytes()).hexdigest())
        for version in (1, 2, 3):
            for row in range(count):
                state = copy.deepcopy(rng.bit_generator.state)
                data_row = module.augment_sample(source['data'][row], rng)
                if len(data_row) != points:
                    ids = rng.choice(len(data_row), points, replace=len(data_row) < points)
                    data_row = data_row[ids]
                result['records'][f'{version}/{row}'] = dict(rng_state=state,
                    sha256_4d=hashlib.sha256(data_row.tobytes()).hexdigest())
            print(json.dumps(dict(version=version, completed=count)), flush=True)
    return result


def main() -> None:
    """显式输入旧增强代码及数据，输出新JSON；不导入Torch或操作GPU。"""
    parser = argparse.ArgumentParser()
    for name in ('train', 'augment-file', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('不覆盖旧参考配方')
    result = export(args.train, args.augment_file)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output)
    print(json.dumps(dict(numpy=result['numpy'], rows=len(result['records']),
                          output_sha256=digest(args.output))))


if __name__ == '__main__':
    main()
