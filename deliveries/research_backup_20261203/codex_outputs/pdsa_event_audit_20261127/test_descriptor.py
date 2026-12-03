"""事件空间适配原型的CPU检查，不运行训练。"""
import unittest
import torch
from descriptor import quadrant_descriptor


class Tests(unittest.TestCase):
    """固定象限语义、边界及输入隔离。"""

    def test_fixed_quadrants(self):
        """缺失前序象限不会导致其他象限错位。"""
        out = quadrant_descriptor(torch.tensor([[[-.3, -.4]]]), 1.)
        torch.testing.assert_close(out, torch.tensor([[0., 0., 0., .5]]))

    def test_center_and_outside(self):
        """中心与半径外点权重零，不产生负值。"""
        out = quadrant_descriptor(torch.tensor([[[0., 0.], [2., 0.]]]), 1.)
        self.assertEqual(out.sum().item(), 0)

    def test_permutation(self):
        """邻居排列不影响描述符。"""
        x = torch.rand(2, 3, 8, 2) - .5
        torch.testing.assert_close(quadrant_descriptor(x, 1.),
                                   quadrant_descriptor(x.flip(-2), 1.))

    def test_gradients(self):
        """有效邻居的距离权重存在有限梯度。"""
        x = torch.tensor([[[.3, .4]]], requires_grad=True)
        quadrant_descriptor(x, 1.).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_invalid_input(self):
        """拒绝把t/x/y三维直接当空间，拒绝非有限值。"""
        for x in (torch.zeros(2, 4, 3), torch.full((2, 4, 2), float('nan'))):
            with self.assertRaises(ValueError):
                quadrant_descriptor(x, 1.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
