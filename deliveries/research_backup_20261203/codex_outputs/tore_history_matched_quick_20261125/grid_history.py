"""基于可观察时间格的TORE查询，不恢复或猜测当前事件的微秒身份。"""
from __future__ import annotations

import numpy as np

from history import HIGH, LOW, validate_events

QUERY_POLICY = 'strict_before_10ms_grid_start_v1'
QUANTUM_US = 10_000
KEY_DTYPE = np.dtype([('pixel', np.int64), ('time', np.float64)])


def validate_queries(queries: np.ndarray) -> np.ndarray:
    """检查[t_us,x,y]查询，时间非负、坐标为传感器内整数像素。"""
    queries = np.asarray(queries, dtype=np.float64)
    if queries.ndim != 2 or queries.shape[1] != 3 or not np.isfinite(queries).all():
        raise ValueError('查询必须为有限[N,3]')
    pixels = queries[:, 1:]
    if (queries < 0).any() or not np.equal(pixels, np.floor(pixels)).all():
        raise ValueError('查询时间非负、像素必须为整数')
    if (pixels >= np.array([240, 180])).any():
        raise ValueError('查询像素越界')
    return queries


def queries_from_h5(points: np.ndarray) -> np.ndarray:
    """解释已实测全库匹配的t=q/29、x/240、y/180，不猜其他协议。"""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError('H5采样点必须为有限[N,4]')
    bins = np.rint(points[:, 0] * 29)
    pixels = np.rint(points[:, 1:3] * [240, 180])
    expected = np.column_stack([bins / 29, pixels / [240, 180], points[:, 3]])
    if not np.allclose(points, expected, atol=2e-6, rtol=0):
        raise ValueError('源H5不符合已恢复的10ms时间格或像素归一化')
    if (bins < 0).any() or (bins > 29).any() or not np.isin(points[:, 3], [-1, 1]).all():
        raise ValueError('源H5时间或极性越界')
    return validate_queries(np.column_stack([bins * QUANTUM_US, pixels]))


def query_history(events: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """矢量化查询两极性各3个严格早于查询时刻的事件，输出[N,12]。"""
    events = validate_events(events)
    queries = validate_queries(queries)
    if (np.diff(events[:, 0]) < 0).any():
        raise ValueError('原始事件必须稳定时间排序')
    pixel = (events[:, 1].astype(np.int64) * 180 + events[:, 2].astype(np.int64)) * 2
    pixel += events[:, 3].astype(np.int64)
    order = np.argsort(pixel, kind='stable')
    grouped = np.empty(len(events), dtype=KEY_DTYPE)
    grouped['pixel'], grouped['time'] = pixel[order], events[order, 0]
    base = (queries[:, 1].astype(np.int64) * 180 + queries[:, 2].astype(np.int64)) * 2
    targets = np.empty((len(queries), 2), dtype=KEY_DTYPE)
    targets['pixel'] = base[:, None] + np.arange(2)
    targets['time'] = queries[:, 0, None]
    flat = targets.reshape(-1)
    end = np.searchsorted(grouped, flat, side='left')
    positions = end[:, None] - np.arange(1, 4)[None]
    safe = np.maximum(positions, 0)
    valid = (positions >= 0) & (grouped['pixel'][safe] == flat['pixel'][:, None])
    delta = flat['time'][:, None] - grouped['time'][safe]
    valid &= delta > 0
    ages = np.clip(np.log1p(np.maximum(delta, 0)), LOW, HIGH)
    ages = (ages - LOW) / (HIGH - LOW)
    ages = np.where(valid, ages, 1).reshape(len(queries), 6)
    mask = valid.reshape(len(queries), 6)
    return np.concatenate([ages, mask], axis=1).astype(np.float32)


def attach_original(events: np.ndarray, points: np.ndarray) -> np.ndarray:
    """保留旧H5全部4通道及行序，只附加时间格起点的历史。"""
    queries = queries_from_h5(points)
    return np.concatenate([points, query_history(events, queries)], axis=1)
