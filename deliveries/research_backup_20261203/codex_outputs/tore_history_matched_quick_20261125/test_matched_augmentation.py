"""不改旧增强4通道的历史扩展测试，覆盖全部80种算子顺序。"""
from __future__ import annotations

import copy
from itertools import permutations
import unittest

import numpy as np

from bundle.augment_data import random_crop, reverse_t, polarity_flip, time_jitter, point_dropout
from matched_history import make_context, apply_operation, final_features, matched_augmented


def fixture() -> tuple[np.ndarray, np.ndarray]:
    """生成96个不同采样格，每格两个微秒候选及额外未采样历史。"""
    index = np.arange(96)
    q, x, p = index % 30, index // 30, index % 2
    first = np.column_stack([q * 10000 + 123, x, np.ones(96), p])
    second = first.copy()
    second[:, 0] += 111
    extra = np.column_stack([np.arange(30) * 10000 + 100,
                            np.full(30, 9), np.ones(30), np.arange(30) % 2])
    raw = np.concatenate([first, second, extra])
    raw = raw[np.argsort(raw[:, 0], kind='stable')]
    points = np.column_stack([q / 29, x / 240, np.ones(96) / 180, p * 2 - 1])
    return raw, points.astype(np.float32)


def replay(sequence: tuple[int, ...]) -> None:
    """用真实旧函数独立生成4维参考，再核对历史扩展与候选因果下界。"""
    raw, points = fixture()
    context = make_context(raw, points)
    left, right = np.random.default_rng(7), np.random.default_rng(7)
    expected = points.copy()
    functions = [random_crop, reverse_t, polarity_flip, time_jitter, point_dropout]
    for index, operation in enumerate(sequence):
        apply_operation(context, operation, left, feature_seed=100 + index)
        function = functions[operation]
        expected = function(expected) if operation in (1, 2) else function(expected, right)
        np.testing.assert_array_equal(context.points[:, :4], expected)
    if len(expected) != len(points):
        a = left.choice(len(expected), len(points), replace=len(expected) < len(points))
        b = right.choice(len(expected), len(points), replace=len(expected) < len(points))
        np.testing.assert_array_equal(a, b)
        context.points, context.bounds = context.points[a], context.bounds[a]
        expected = expected[b]
    result, proof = final_features(context)
    np.testing.assert_array_equal(result[:, :4], expected)
    assert np.isfinite(result).all()
    assert proof['min_candidate_margin_us'] >= 0


class MatchedTests(unittest.TestCase):
    """验证裁剪轨迹、随机流和严格旧样本保持。"""

    def test_all_eighty_operation_orders(self) -> None:
        """20种有序双算子与60种有序三算子全部保持原4通道。"""
        for size in (2, 3):
            for sequence in permutations(range(5), size):
                with self.subTest(sequence=sequence):
                    replay(sequence)

    def test_missing_server_crop_trace_rejected(self) -> None:
        """实际导出不能退回本地相同时间戳排序。"""
        raw, points = fixture()
        for seed in range(100):
            rng = np.random.default_rng(seed)
            state = copy.deepcopy(rng.bit_generator.state)
            operations = rng.choice(5, size=rng.integers(2, 4), replace=False)
            if 0 in operations:
                with self.assertRaisesRegex(ValueError, '裁剪轨迹'):
                    matched_augmented(raw, points, state, 42, require_crop_trace=True)
                break
        else:
            self.fail('未构造出包含裁剪的种子')

    def test_bad_crop_indices_rejected(self) -> None:
        """重复/越界/长度错误的服务器索引不能被接受。"""
        raw, points = fixture()
        context = make_context(raw, points)
        context.crop_indices = np.array([1, 1, 500])
        with self.assertRaisesRegex(ValueError, '裁剪索引'):
            apply_operation(context, 0, np.random.default_rng(42), 1)

    def test_future_bound_rejected(self) -> None:
        """故意把查询时刻移到当前候选之后，必须明确失败。"""
        raw, points = fixture()
        context = make_context(raw, points)
        context.bounds[0] = [10, 11]
        with self.assertRaisesRegex(ValueError, '未来泄漏'):
            final_features(context)

    def test_duplicate_sampled_cells_rejected(self) -> None:
        """同格不同抖动无法唯一扩展时，不能随意挑一份噪声。"""
        raw, points = fixture()
        points[1] = points[0]
        with self.assertRaisesRegex(ValueError, '重复时间格点'):
            make_context(raw, points)


if __name__ == '__main__':
    unittest.main(verbosity=2)
