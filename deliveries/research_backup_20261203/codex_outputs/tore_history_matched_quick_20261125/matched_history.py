"""严格保留旧增强4通道；对新历史流作确定性扩展并维护因果下界。"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from bundle.augment_data import random_crop, reverse_t, polarity_flip, time_jitter, point_dropout
from grid_history import query_history, queries_from_h5

SCALE_US = 290_000.0
QUERY_POLICY = 'transformed_10ms_interval_lower_bound_v1'


def packed(events: np.ndarray) -> np.ndarray:
    """将原始10ms格、像素和0/1极性编码，供来源关联。"""
    t = np.floor(events[:, 0] / 10000).astype(np.int64)
    return (((t * 240 + events[:, 1]) * 180 + events[:, 2]) * 2 + events[:, 3]).astype(np.int64)


@dataclass
class Context:
    """历史流、可观察时间、原始采样点ID及其可能时间区间。"""

    events: np.ndarray
    observed: np.ndarray
    source_ids: np.ndarray
    cells: np.ndarray
    points: np.ndarray
    bounds: np.ndarray
    original_count: int
    crop_indices: np.ndarray | None = None

    def filter_events(self, keep: np.ndarray) -> None:
        """同步过滤真实历史流的全部旁路字段。"""
        self.events = self.events[keep]
        self.observed = self.observed[keep]
        self.source_ids = self.source_ids[keep]
        self.cells = self.cells[keep]


def make_context(events: np.ndarray, points: np.ndarray) -> Context:
    """把所有可能微秒候选关联到旧采样点，不挑选其中某一个。"""
    queries = queries_from_h5(points)
    candidate = np.column_stack([queries[:, 0], queries[:, 1:], points[:, 3] > 0])
    point_keys = packed(candidate)
    if len(np.unique(point_keys)) != len(point_keys):
        raise ValueError('原样有重复时间格点，暂不允许不唯一的抖动扩展')
    cells = packed(events)
    order = np.argsort(point_keys)
    positions = np.searchsorted(point_keys[order], cells)
    safe = np.minimum(positions, len(order) - 1)
    matched = (positions < len(order)) & (point_keys[order[safe]] == cells)
    source_ids = np.where(matched, order[safe], -1)
    latent = events.astype(np.float64).copy()
    latent[:, 0] /= SCALE_US
    observed = (np.floor(events[:, 0] / 10000) / 29).astype(np.float32)
    tagged = np.column_stack([points, np.arange(len(points), dtype=np.float32)])
    lower = queries[:, 0] / SCALE_US
    bounds = np.column_stack([lower, lower + 10000 / SCALE_US])
    return Context(latent, observed, source_ids, cells, tagged, bounds, len(points))


def keep_known_cells(context: Context, ids: np.ndarray) -> np.ndarray:
    """返回仍保留的已采样格；未采样格由各增强的扩展规则决定。"""
    selected = np.zeros(context.original_count, dtype=bool)
    selected[ids.astype(int)] = True
    return (context.source_ids >= 0) & selected[np.maximum(context.source_ids, 0)]


def apply_crop(context: Context, rng: np.random.Generator) -> None:
    """重放旧裁剪，扩展到历史时间范围；不改变旧采样点的任何值。"""
    probe = np.random.default_rng()
    probe.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
    size = max(10, int(len(context.points) * .8))
    order = np.argsort(context.points[:, 0])
    start = int(probe.integers(0, len(order) - size + 1))
    ids = order[start:start + size]
    if context.crop_indices is not None:
        ids = np.asarray(context.crop_indices, dtype=np.int64)
        if len(ids) != size or len(np.unique(ids)) != size or (ids < 0).any() or (ids >= len(order)).any():
            raise ValueError('服务器裁剪索引不合法')
    retained = context.points[ids]
    low, high = retained[:, 0].min(), retained[:, 0].max()
    unknown = (context.source_ids < 0) & (context.observed >= low - 2e-6)
    unknown &= context.observed <= high + 2e-6
    context.filter_events(keep_known_cells(context, retained[:, 4]) | unknown)
    context.bounds = context.bounds[ids]
    if high > low:
        span = float(high - low)
        context.events[:, 0] = (context.events[:, 0] - float(low)) / span
        context.observed = ((context.observed - low) / (high - low)).astype(np.float32)
        context.bounds = (context.bounds - float(low)) / span
    else:
        context.events[:, 0] = 0
        context.observed[:] = 0
        context.bounds[:] = 0
    result = random_crop(context.points, rng)
    if context.crop_indices is not None:
        result = retained.copy()
        result[:, 0] = (result[:, 0] - low) / (high - low) if high > low else 0
    context.points = result


def apply_dropout(context: Context, rng: np.random.Generator) -> None:
    """重放旧丢点；删除对应历史格，其他未采样格不伪造删除身份。"""
    probe = np.random.default_rng()
    probe.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
    size = int(len(context.points) * .9)
    ids = probe.choice(len(context.points), size, replace=False)
    kept = keep_known_cells(context, context.points[ids, 4]) | (context.source_ids < 0)
    context.filter_events(kept)
    context.bounds = context.bounds[ids]
    context.points = point_dropout(context.points, rng)


def apply_jitter(context: Context, rng: np.random.Generator,
                 feature_seed: int) -> None:
    """旧点使用原噪声；其所有微秒候选共享噪声，额外历史格独立固定抽样。"""
    probe = np.random.default_rng()
    probe.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
    point_noise = probe.normal(0, .02, len(context.points))
    _, inverse = np.unique(context.cells, return_inverse=True)
    feature_rng = np.random.default_rng(feature_seed)
    noise = feature_rng.normal(0, .02, int(inverse.max()) + 1)[inverse]
    by_id = np.zeros(context.original_count)
    by_id[context.points[:, 4].astype(int)] = point_noise
    known = context.source_ids >= 0
    noise[known] = by_id[context.source_ids[known]]
    context.events[:, 0] = np.clip(context.events[:, 0] + noise, 0, 1)
    context.observed = np.clip(context.observed + noise, 0, 1).astype(np.float32)
    context.bounds = np.clip(context.bounds + point_noise[:, None], 0, 1)
    context.points = time_jitter(context.points, rng)


def apply_operation(context: Context, operation: int,
                    rng: np.random.Generator, feature_seed: int) -> None:
    """执行旧增强函数及新历史流扩展；新通道随机流与旧增强隔离。"""
    if operation == 0:
        apply_crop(context, rng)
    elif operation == 1:
        context.events[:, 0] = 1 - context.events[:, 0]
        context.observed = 1 - context.observed
        context.bounds = 1 - context.bounds[:, ::-1]
        context.points = reverse_t(context.points)
    elif operation == 2:
        context.events[:, 3] = 1 - context.events[:, 3]
        context.points = polarity_flip(context.points)
    elif operation == 3:
        apply_jitter(context, rng, feature_seed)
    elif operation == 4:
        apply_dropout(context, rng)
    else:
        raise ValueError('未知旧增强算子')


def final_features(context: Context) -> tuple[np.ndarray, dict]:
    """取可能时间区间下界；断言早于所有保留微秒候选，再查询历史。"""
    ids = context.points[:, 4].astype(int)
    candidate_min = np.full(context.original_count, np.inf)
    known = context.source_ids >= 0
    np.minimum.at(candidate_min, context.source_ids[known], context.events[known, 0])
    lower = context.bounds[:, 0]
    if not np.isfinite(candidate_min[ids]).all():
        raise ValueError('保留点在历史流中没有候选，拒绝编造')
    query_time = lower * SCALE_US - .001
    margin = candidate_min[ids] * SCALE_US - query_time
    if (margin < 0).any():
        raise ValueError('查询越过某个可能当前事件，拒绝未来泄漏')
    raw = context.events.copy()
    raw[:, 0] *= SCALE_US
    shift = max(0., -min(float(raw[:, 0].min()), float(query_time.min())))
    raw[:, 0] += shift
    raw = raw[np.argsort(raw[:, 0], kind='stable')]
    points = context.points[:, :4].copy()
    queries = np.column_stack([query_time + shift, np.rint(points[:, 1] * 240),
                               np.rint(points[:, 2] * 180)])
    features = np.concatenate([points, query_history(raw, queries)], axis=1)
    return features, dict(min_candidate_margin_us=float(margin.min()),
                          context_events=len(raw), future_candidate_violations=0)


def matched_augmented(events: np.ndarray, points: np.ndarray, rng_state: dict,
                      feature_seed: int, crop_indices: np.ndarray | None = None,
                      require_crop_trace: bool = False) -> tuple[np.ndarray, dict]:
    """相同旧RNG状态得到完全相同4通道，历史采用明确的新流扩展规则。"""
    context = make_context(events, points)
    context.crop_indices = crop_indices
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(rng_state)
    operations = rng.choice(5, size=rng.integers(2, 4), replace=False)
    if require_crop_trace and 0 in operations and crop_indices is None:
        raise ValueError('缺服务器真实裁剪轨迹，不能依赖本地相同时间戳排序')
    for index, operation in enumerate(operations):
        apply_operation(context, int(operation), rng, feature_seed + index)
    if len(context.points) != len(points):
        size = len(context.points)
        selected = rng.choice(size, len(points), replace=size < len(points))
        context.points = context.points[selected]
        context.bounds = context.bounds[selected]
    result, proof = final_features(context)
    proof['operations'] = operations.tolist()
    return result, proof
