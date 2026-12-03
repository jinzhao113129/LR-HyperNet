"""TORE启发的点历史：微秒时间、同像素、双极性、先查询再更新。"""
from __future__ import annotations

import numpy as np

K = 3
LOW = np.log(150.0)
HIGH = np.log(5_000_000.0)


def validate_events(events: np.ndarray) -> np.ndarray:
    """校验原始[t_us,x,y,p]，返回float64数组；p必须为0或1。"""
    events = np.asarray(events, dtype=np.float64)
    if events.ndim != 2 or events.shape[1] != 4 or not len(events):
        raise ValueError('原始事件必须是非空[N,4]')
    if not np.isfinite(events).all() or not np.isin(events[:, 3], [0, 1]).all():
        raise ValueError('时间/坐标必须有限，原始极性必须0/1')
    if (events[:, :3] < 0).any() or not np.equal(events[:, 1:3],
                                               np.floor(events[:, 1:3])).all():
        raise ValueError('时间非负，像素坐标必须非负整数')
    return events


def encode_history(events: np.ndarray) -> np.ndarray:
    """输入真实事件序列，输出原索引顺序[N,12]年龄与mask；不含当前事件。"""
    events = validate_events(events)
    output = np.zeros((len(events), 12), dtype=np.float32)
    output[:, :6] = 1.0
    queues: dict[tuple[int, int, int], list[float]] = {}
    for index in np.argsort(events[:, 0], kind='stable'):
        time, x, y, polarity = events[index]
        for sign in (0, 1):
            queue = queues.get((int(x), int(y), sign), [])
            for rank, past in enumerate(reversed(queue)):
                slot = sign * K + rank
                age = np.clip(np.log1p(time - past), LOW, HIGH)
                output[index, slot] = (age - LOW) / (HIGH - LOW)
                output[index, 6 + slot] = 1.0
        key = (int(x), int(y), int(polarity))
        queues.setdefault(key, []).append(time)
        queues[key] = queues[key][-K:]
    return output


def normalize_points(events: np.ndarray, origin: float,
                     scale: float, quantum: float = 0.0) -> np.ndarray:
    """按清单复现旧H5归一化；quantum>0表示历史管线时间量化。"""
    events = validate_events(events)
    if scale <= 0 or quantum < 0:
        raise ValueError('时间尺度必须正数，量化间隔不能负数')
    output = events.astype(np.float32)
    time = events[:, 0]
    if quantum:
        time = np.floor(time / quantum) * quantum
    output[:, 0] = (time - origin) / scale
    output[:, 1] /= 240.0
    output[:, 2] /= 180.0
    output[:, 3] = output[:, 3] * 2.0 - 1.0
    return output


def sample_with_history(events: np.ndarray, ids: np.ndarray,
                        points: np.ndarray) -> np.ndarray:
    """按真实事件索引附加历史；重复采样只复制特征，不更新FIFO。"""
    events = validate_events(events)
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu':
        raise ValueError('事件索引必须一维整数')
    if (ids < 0).any() or (ids >= len(events)).any():
        raise ValueError('事件索引越界')
    if points.shape != (len(ids), 4) or not np.isfinite(points).all():
        raise ValueError('采样点必须为有限[N,4]')
    return np.concatenate([points, encode_history(events)[ids]], axis=1)
