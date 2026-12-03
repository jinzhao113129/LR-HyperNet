"""历史快测缓存校验与按需读取；不在加载时再次执行旧增强。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def digest(path: Path) -> str:
    """分块计算摘要，用于训练前冻结完整缓存。"""
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def check_cache(root: Path, strict: bool = True) -> dict:
    """校验完整标记、数量、来源和SHA；partial数据不允许训练。"""
    report = json.loads((root / 'cache_manifest.json').read_text(encoding='utf-8'))
    if report.get('ready') is not True or report.get('schema') != 'tore_matched_cache_v1':
        raise ValueError('历史缓存没有通过完整校验，禁止启动')
    if report.get('query_policy') != 'transformed_10ms_interval_lower_bound_v1':
        raise ValueError('历史查询协议不匹配')
    if report.get('augmentation') != 'legacy_exact_3versions_v1':
        raise ValueError('不是保持旧增强输入的缓存')
    if any(len(report.get(key, '')) != 64 for key in ('legacy_recipe_sha256', 'crop_trace_sha256')):
        raise ValueError('缺少服务器旧增强/裁剪来源摘要')
    if report.get('k') != 3 or report.get('augment') != 3:
        raise ValueError('快测固定K3和增强3')
    for split, count in [('train', 14384), ('test', 934)]:
        path = root / (split + '.h5')
        if digest(path) != report['splits'][split]['sha256']:
            raise ValueError('历史缓存SHA不一致')
        with h5py.File(path) as source:
            if not source.attrs.get('completed', False):
                raise ValueError('缓存未写完')
            shape = source['data'].shape
            if shape[-1] != 16 or (strict and shape != (count, 10240, 16)):
                raise ValueError('缓存数据形状不正确')
            if len(source['label']) != shape[0] or len(source['mark']) != shape[0]:
                raise ValueError('标签或mark数量不匹配')
            if strict:
                original = 3596 if split == 'train' else 934
                versions = 4 if split == 'train' else 1
                expected_rows = np.tile(np.arange(original), versions)
                if not np.array_equal(source['source_row'][:], expected_rows):
                    raise ValueError('原样/增强行对应关系错误')
                if not np.array_equal(source['version'][:], np.repeat(np.arange(versions), original)):
                    raise ValueError('增强版本数或顺序错误')
                for key in ('label', 'mark'):
                    if not np.array_equal(source[key][:], np.tile(source[key][:original], versions)):
                        raise ValueError('增强改变标签或mark')
                if sorted(np.unique(source['label'][:]).tolist()) != list(range(101)):
                    raise ValueError('缓存未覆盖101类')
    return report


class HistoryDataset(Dataset):
    """每次读取一条H5，避免16通道全量载入内存及多进程句柄共享。"""

    def __init__(self, path: Path, mode: str = 'history') -> None:
        """接收缓存路径及history/control模式；后者读取相同前4通道。"""
        if mode not in ('history', 'control'):
            raise ValueError('未知历史模式')
        self.path, self.mode = Path(path), mode
        with h5py.File(self.path) as source:
            self.size = len(source['label'])
            self.marks = source['mark'][:]

    def __len__(self) -> int:
        """返回缓存中的增强后记录数量。"""
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """读取一条数据；不做随机变换，标签始终为标量int64。"""
        with h5py.File(self.path) as source:
            channels = 16 if self.mode == 'history' else 4
            data = np.asarray(source['data'][index, :, :channels], dtype=np.float32)
            label = int(np.asarray(source['label'][index]).item())
        if not np.isfinite(data).all():
            raise ValueError('缓存包含非有限值')
        if self.mode == 'history' and ((data[:, 4:10] < 0).any()
                or (data[:, 4:10] > 1).any() or not np.isin(data[:, 10:], [0, 1]).all()):
            raise ValueError('历史年龄或有效性标记不合法')
        return torch.from_numpy(data), torch.tensor(label, dtype=torch.long)


def loaders(args: object) -> tuple:
    """保持原训练器批量/打乱方式；缓存已含增强，不再执行augment_data。"""
    root = Path(args.tore_cache)
    check_cache(root)
    train = HistoryDataset(root / 'train.h5', args.tore_mode)
    test = HistoryDataset(root / 'test.h5', args.tore_mode)
    train_loader = torch.utils.data.DataLoader(train, batch_size=args.batch_size,
        shuffle=True, num_workers=4, drop_last=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=args.batch_size,
        shuffle=False, num_workers=0, drop_last=False)
    return train_loader, test_loader, test.marks
