"""数据来源恢复脚本CPU测试，不访问GPU或服务器。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

from probe_raw_mapping import keys, score
from recover_record_sources import check_member, query_for


class SourceRecoveryTests(unittest.TestCase):
    """验证全点匹配、量化歧义计数及边界。"""

    def test_300ms_quantization_not_30ms(self) -> None:
        """相同30格可来自300ms/10ms，而不是一定30ms/1ms。"""
        raw = np.array([[500, 1, 2, 0], [10500, 1, 2, 1], [290500, 3, 2, 0]])
        query = keys(np.array([0, 1, 29]), raw[:, 1], raw[:, 2], raw[:, 3])
        self.assertEqual(score(raw, query, 10000, 0, 300000)['matched'], 3)
        self.assertLess(score(raw, query, 1000, 35000, 65000)['matched'], 3)

    def test_ambiguity_is_reported_not_resolved(self) -> None:
        """同时间格两个微秒事件只计为歧义，不产生伪造索引。"""
        raw = np.array([[10500, 1, 2, 0], [10900, 1, 2, 0]])
        query = keys(np.array([1]), np.array([1]), np.array([2]), np.array([0]))
        self.assertEqual(score(raw, query, 10000, 0, 300000),
                         dict(matched=1, ambiguous=1, max_multiplicity=2))

    def test_query_grid_and_pixels(self) -> None:
        """归一化输入必须能还原整数像素与统一29分母。"""
        points = np.column_stack([np.arange(30) / 29, np.ones(30) / 240,
                                  np.ones(30) / 180, np.ones(30)])
        _, denominator = query_for(points.astype(np.float32))
        self.assertEqual(denominator, 29)
        points[0, 1] += .001
        with self.assertRaises(ValueError):
            query_for(points)

    def test_full_check_catches_non_anchor_mismatch(self) -> None:
        """锚点通过不能代替全部点校验。"""
        raw = np.column_stack([np.arange(100) * 1000, np.arange(100),
                               np.ones(100), np.zeros(100)])
        query = keys(raw[:, 0] // 10000, raw[:, 1], raw[:, 2], raw[:, 3])
        anchors = query[[0, 20, 40, 60, 80]]
        bad_query = query.copy()
        bad_query[99] += 10_000_000
        rows = [dict(key='test/0', query=bad_query, anchors=anchors)]
        result = {'test/0': dict(matches=[])}
        self.assertEqual(check_member(raw, 'x.bin', rows, result), 0)
        rows[0]['query'] = query
        self.assertEqual(check_member(raw, 'x.bin', rows, result), 1)

    def test_window_is_half_open(self) -> None:
        """300ms恰好边界不进入[0,300ms)窗口。"""
        raw = np.array([[299999, 1, 2, 0], [300000, 1, 2, 0]])
        query = keys(np.array([29, 30]), np.array([1, 1]), np.array([2, 2]), np.array([0, 0]))
        self.assertEqual(score(raw, query, 10000, 0, 300000)['matched'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
