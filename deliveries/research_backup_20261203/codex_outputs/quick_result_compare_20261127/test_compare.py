"""配对统计工具的CPU自测。"""
import unittest
import numpy as np
from compare import compare, exact_mcnemar


class Tests(unittest.TestCase):
    """手算纠错伤害与拒绝不匹配口径。"""

    def data(self, predicted):
        """构造唯一记录的最小预测表。"""
        return dict(y_true=np.array([0, 0, 0, 0]), y_pred=np.array(predicted),
                    mark=np.arange(4), eval_seed=42, batch=8)

    def test_counts(self):
        """三次纠错、一次伤害，净提升50pp。"""
        report = compare(self.data([1, 1, 1, 0]), self.data([0, 0, 0, 1]), 1000)
        self.assertEqual((report['fixes'], report['harms'], report['delta_pp']), (3, 1, 50.))
        self.assertEqual(report['mcnemar_exact_p'], .625)

    def test_identical(self):
        """相同预测差零，区间零、p=1。"""
        data = self.data([0, 1, 0, 1])
        report = compare(data, data, 1000)
        self.assertEqual(report['paired_bootstrap95_pp'], [0., 0.])
        self.assertEqual(exact_mcnemar(0, 0), 1.)

    def test_mismatch(self):
        """顺序、标签、评估批量不同均拒绝。"""
        a = self.data([0, 0, 1, 1])
        for key, value in [('mark', np.arange(4)[::-1]), ('batch', 4),
                           ('y_true', np.ones(4))]:
            b = dict(a, **{key: value})
            with self.assertRaises(ValueError):
                compare(a, b, 100)


if __name__ == '__main__':
    unittest.main(verbosity=2)
