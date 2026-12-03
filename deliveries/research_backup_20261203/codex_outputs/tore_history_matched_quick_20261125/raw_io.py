"""只读解析N-Caltech101五字节事件，不解压或覆盖原始压缩包。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

import numpy as np


def sha256(path: Path) -> str:
    """分块计算文件SHA256，不将整个大文件读入内存。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def decode_bin(payload: bytes) -> np.ndarray:
    """解析五字节格式，处理y=240溢出标记，返回[t_us,x,y,p]。"""
    if not payload or len(payload) % 5:
        raise ValueError('原始bin长度必须为非零5的倍数')
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 5).astype(np.int64)
    overflow = raw[:, 1] == 240
    time = ((raw[:, 2] & 127) << 16) | (raw[:, 3] << 8) | raw[:, 4]
    time += np.cumsum(overflow) * 8192
    result = np.column_stack([time, raw[:, 0], raw[:, 1], raw[:, 2] >> 7])
    result = result[~overflow]
    if not len(result) or (np.diff(result[:, 0]) < 0).any():
        raise ValueError('无有效事件或原始时间非单调，拒绝猜测顺序')
    if (result[:, 1] >= 240).any() or (result[:, 2] >= 180).any():
        raise ValueError('像素超出N-Caltech101范围')
    return result


def read_member(archive: zipfile.ZipFile, name: str,
                expected_hash: str | None = None) -> np.ndarray:
    """验证成员内容摘要后解析；不信任文件名推断类别或样本归属。"""
    payload = archive.read(name)
    if expected_hash and hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError('原始成员SHA不匹配：' + name)
    return decode_bin(payload)
