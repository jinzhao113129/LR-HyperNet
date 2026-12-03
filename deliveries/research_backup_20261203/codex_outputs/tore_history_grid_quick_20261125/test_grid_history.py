"""时间格查询CPU验证：独立慢速参考、增强、来源全点检查。"""
from __future__ import annotations

import unittest

import numpy as np

from augmentation import transform
from grid_augmentation import augmented_grid_sample
from grid_history import query_history, queries_from_h5
from history import HIGH, LOW
from prepare_grid_cache import verify_quantized_support


def slow_reference(events: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """直接逐查询逐极性筛全部事件，独立验证矢量化索引。"""
    result = np.zeros((len(queries), 12), dtype=np.float32)
    result[:, :6] = 1
    for index, (time, x, y) in enumerate(queries):
        for sign in (0, 1):
            selected = events[(events[:, 0] < time) & (events[:, 1] == x)
                              & (events[:, 2] == y) & (events[:, 3] == sign)]
            for rank, past in enumerate(selected[-3:][::-1, 0]):
                slot = sign * 3 + rank
                result[index, slot] = (np.clip(np.log1p(time - past), LOW, HIGH) - LOW) / (HIGH - LOW)
                result[index, 6 + slot] = 1
    return result


class GridHistoryTests(unittest.TestCase):
    """验证量化造成的歧义不会引入未来事件。"""

    def test_vectorized_against_independent_reference(self) -> None:
        """不同密度、同时间戳、双极性与重复查询都与慢实现一致。"""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            events = np.column_stack([np.sort(rng.integers(0, 300000, 500)),
                rng.integers(0, 4, 500), rng.integers(0, 3, 500), rng.integers(0, 2, 500)])
            queries = np.column_stack([rng.integers(0, 30, 120) * 10000,
                rng.integers(0, 4, 120), rng.integers(0, 3, 120)])
            np.testing.assert_array_equal(query_history(events, queries),
                                          slow_reference(events, queries))

    def test_strict_timestamp_boundary_and_ambiguity(self) -> None:
        """5984/6014微秒无需选身份；0格无历史，10ms格只读其前事件。"""
        events = np.array([[5984, 22, 53, 1], [6014, 22, 53, 1], [10000, 22, 53, 1]])
        queries = np.array([[0, 22, 53], [10000, 22, 53], [10000, 22, 53]])
        result = query_history(events, queries)
        self.assertEqual(result[0, 6:].sum(), 0)
        self.assertEqual(result[1, 6:].sum(), 2)
        np.testing.assert_array_equal(result[1], result[2])
        np.testing.assert_array_equal(result, query_history(events[:2], queries))

    def test_each_augmented_stream_recomputed(self) -> None:
        """五个算子后重新查询，与独立参考一致，不继承旧历史。"""
        raw = np.column_stack([np.arange(120) * 2000, np.arange(120) % 2,
                               np.ones(120), np.arange(120) % 2])
        for operation in ('crop', 'reverse', 'flip', 'jitter', 'dropout'):
            events = transform(raw, operation, np.random.default_rng(42))
            query = events[::4, :3].copy()
            query[:, 0] = np.floor(query[:, 0] / 10000) * 10000
            np.testing.assert_array_equal(query_history(events, query),
                                          slow_reference(events, query))

    def test_augmented_sample_repeatability(self) -> None:
        """完整增强+采样+历史特征可逐元素复现。"""
        raw = np.column_stack([np.arange(120) * 2000, np.ones(120),
                               np.ones(120), np.arange(120) % 2])
        a, first = augmented_grid_sample(raw, np.random.SeedSequence([42, 1, 2]), 256)
        b, second = augmented_grid_sample(raw, np.random.SeedSequence([42, 1, 2]), 256)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(first, second)
        self.assertEqual(a.shape, (256, 16))

    def test_h5_grid_and_full_source_support(self) -> None:
        """源坐标/极性/时间格必须逐点有真实支持，不能只看记录名。"""
        raw = np.column_stack([np.arange(30) * 10000 + 1, np.ones(30),
                               np.ones(30), np.arange(30) % 2])
        points = raw.astype(np.float32)
        points[:, 0] = np.arange(30) / 29
        points[:, 1:3] /= [240, 180]
        points[:, 3] = points[:, 3] * 2 - 1
        verify_quantized_support(raw, points)
        queries_from_h5(points)
        points[2, 1] = 5 / 240
        with self.assertRaises(ValueError):
            verify_quantized_support(raw, points)

    def test_invalid_queries(self) -> None:
        """错误坐标、NaN和无序时间明确报错，不默默重排。"""
        raw = np.array([[100, 1, 1, 0], [200, 1, 1, 1]])
        for query in ([[100, 240, 0]], [[-1, 0, 0]], [[100, .5, 0]], [[float('nan'), 0, 0]]):
            with self.assertRaises(ValueError):
                query_history(raw, query)
        with self.assertRaises(ValueError):
            query_history(raw[::-1], [[100, 1, 1]])


if __name__ == '__main__':
    unittest.main(verbosity=2)
