"""完整原始流增强后，在同样10ms格起点查询历史，再采样。"""
from __future__ import annotations

import numpy as np

from augmentation import transform
from grid_history import QUANTUM_US, query_history
from history import normalize_points, validate_events


def augmented_grid_sample(events: np.ndarray, seed: np.random.SeedSequence,
                          count: int = 10240) -> tuple[np.ndarray, list[str]]:
    """组合2–3个既有算子；不把补点写入历史，不复用增强前缓存。"""
    rng = np.random.default_rng(seed)
    events = validate_events(events)
    names = ['crop', 'reverse', 'flip', 'jitter', 'dropout']
    operations = rng.choice(names, int(rng.integers(2, 4)), replace=False).tolist()
    for operation in operations:
        events = transform(events, operation, rng)
    ids = rng.choice(len(events), count, replace=len(events) < count)
    chosen = events[ids]
    origin = float(chosen[:, 0].min())
    scale = max(float(chosen[:, 0].max() - origin), 1.0)
    points = normalize_points(chosen, origin, scale)
    queries = chosen[:, :3].copy()
    queries[:, 0] = np.floor(queries[:, 0] / QUANTUM_US) * QUANTUM_US
    history = query_history(events, queries)
    return np.concatenate([points, history], axis=1), operations
