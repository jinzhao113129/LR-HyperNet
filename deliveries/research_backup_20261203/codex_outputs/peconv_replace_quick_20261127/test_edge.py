"""替换接口与完整骨干CPU测试。"""
import copy
import unittest
import torch
from run import make_model
from peconv_event import EdgePool

torch.set_num_threads(2)


class Tests(unittest.TestCase):
    """差分池化、置换、完整反传与恢复。"""

    def test_hand_calculation(self):
        """先差分再max，MLP输入可手工核对。"""
        block = EdgePool(2, 2)
        block.mlp = torch.nn.Identity()
        neighbors = torch.tensor([[[[2., 1.], [4., -2.]]]])
        center = torch.tensor([[[1., 0.]]])
        torch.testing.assert_close(block(neighbors, center), torch.tensor([[[3., 1.]]]))
        torch.testing.assert_close(block(neighbors.flip(-2), center), block(neighbors, center))
        torch.testing.assert_close(block(center.unsqueeze(-2).expand_as(neighbors), center), torch.zeros_like(center))

    def test_full_model_restore_and_gradients(self):
        """替换块/TFA梯度有限，SFA/AGG参数移除，单条推理严格恢复。"""
        model = make_model('edge', tiny=True)
        self.assertEqual(len(model.fft_sptaial_list), 0)
        self.assertEqual(len(model.aggregation_list), 0)
        x = torch.rand(2, 4, 128)
        model(x).square().mean().backward()
        for block in model.edge_pool_blocks:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.fft_temporal_list.parameters()))
        self.assertTrue(all(g.edge_pool_inputs is None for g in model.local_grouper_list))
        other = make_model('edge', tiny=True)
        other.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        model.eval(); other.eval()
        torch.manual_seed(42); a = model(x[:1])
        torch.manual_seed(42); b = other(x[:1])
        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
