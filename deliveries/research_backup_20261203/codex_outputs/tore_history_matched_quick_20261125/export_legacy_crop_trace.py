"""服务器CPU记录旧裁剪实际索引，消除跨平台argsort相同时间戳差异。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np


def digest(path: Path) -> str:
    """分块计算审查文件摘要。"""
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def capture(args: argparse.Namespace) -> dict:
    """调用原增强本身并断言全部4维摘要未改变，只旁录裁剪位置。"""
    reference = json.loads(args.recipe.read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('actual_legacy_augment', args.augment_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.random_crop
    active = {}
    def recording_crop(points: np.ndarray, rng: np.random.Generator,
                       crop_ratio: float = .8) -> np.ndarray:
        """克隆RNG观测实际排序索引，不改变原函数消耗或输出。"""
        probe = np.random.default_rng()
        probe.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
        size = max(10, int(len(points) * crop_ratio))
        start = int(probe.integers(0, len(points) - size + 1))
        active['indices'] = np.argsort(points[:, 0])[start:start + size]
        return original(points, rng, crop_ratio)
    module.random_crop = recording_crop
    rng = np.random.default_rng(42)
    with h5py.File(args.output, 'x') as output, h5py.File(args.train) as source:
        indices = output.create_dataset('crop_indices', (3, 3596, 8192), dtype='uint16',
            chunks=(1, 1, 8192), compression='gzip', compression_opts=1, shuffle=True)
        counts = output.create_dataset('crop_count', (3, 3596), dtype='uint16')
        for version in (1, 2, 3):
            for row in range(3596):
                active.clear()
                augmented = module.augment_sample(source['data'][row], rng)
                if len(augmented) != 10240:
                    picked = rng.choice(len(augmented), 10240, replace=len(augmented) < 10240)
                    augmented = augmented[picked]
                expected = reference['records'][f'{version}/{row}']['sha256_4d']
                if hashlib.sha256(augmented.tobytes()).hexdigest() != expected:
                    raise ValueError(f'增强输出变化 {version}/{row}')
                selected = active.get('indices', [])
                counts[version - 1, row] = len(selected)
                if len(selected):
                    indices[version - 1, row, :len(selected)] = selected
            output.flush()
            print(json.dumps(dict(version=version, rows_checked=3596)), flush=True)
        output.attrs.update(completed=True, recipe_sha256=digest(args.recipe),
                            numpy=np.__version__, verified_augmented_rows=10788)
    return dict(sha256=digest(args.output), bytes=args.output.stat().st_size,
                rows_verified=10788, numpy=np.__version__)


def main() -> None:
    """新输出拒绝覆盖，不导入Torch，不修改正在跑的程序。"""
    parser = argparse.ArgumentParser()
    for name in ('train', 'augment-file', 'recipe', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('不覆盖旧裁剪轨迹')
    print(json.dumps(capture(args)))


if __name__ == '__main__':
    main()
