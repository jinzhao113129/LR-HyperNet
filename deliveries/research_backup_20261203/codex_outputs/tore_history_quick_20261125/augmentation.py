"""原始事件级增强：先变换真实历史，再采样；不把补点当真实事件。"""
from __future__ import annotations

import numpy as np

from history import normalize_points, sample_with_history, validate_events


def transform(events: np.ndarray, operation: str,
              rng: np.random.Generator) -> np.ndarray:
    """对完整窗口执行一个增强算子，返回时间稳定排序后的真实事件。"""
    events = validate_events(events).copy()
    if operation == 'crop':
        size = max(1, int(len(events) * 0.8))
        start = int(rng.integers(0, len(events) - size + 1))
        events = events[start:start + size]
    elif operation == 'reverse':
        events[:, 0] = events[:, 0].min() + events[:, 0].max() - events[:, 0]
    elif operation == 'flip':
        events[:, 3] = 1 - events[:, 3]
    elif operation == 'jitter':
        low, high = events[:, 0].min(), events[:, 0].max()
        noise = rng.normal(0, 0.02 * (high - low), len(events))
        events[:, 0] = np.clip(events[:, 0] + noise, low, high)
    elif operation == 'dropout':
        ids = np.sort(rng.choice(len(events), max(1, int(len(events) * .9)),
                                 replace=False))
        events = events[ids]
    else:
        raise ValueError('未知增强：' + operation)
    return events[np.argsort(events[:, 0], kind='stable')]


def augmented_sample(events: np.ndarray, seed: np.random.SeedSequence,
                     count: int = 10240) -> tuple[np.ndarray, list[str]]:
    """固定独立种子，组合2–3算子后重建历史；返回[N,16]及算子清单。"""
    rng = np.random.default_rng(seed)
    events = validate_events(events)
    events = events[np.argsort(events[:, 0], kind='stable')]
    names = ['crop', 'reverse', 'flip', 'jitter', 'dropout']
    operations = rng.choice(names, int(rng.integers(2, 4)), replace=False).tolist()
    for operation in operations:
        events = transform(events, operation, rng)
    ids = rng.choice(len(events), count, replace=len(events) < count)
    origin = float(events[ids, 0].min())
    scale = max(float(events[ids, 0].max() - origin), 1.0)
    points = normalize_points(events[ids], origin, scale)
    return sample_with_history(events, ids, points), operations
