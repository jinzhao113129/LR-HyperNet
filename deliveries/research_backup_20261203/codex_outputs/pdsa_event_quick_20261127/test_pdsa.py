"""结构修正完整骨干CPU检查，真实GPU大输入另验收。"""
import copy
import unittest
import torch
from run import make_model
from pdsa_event import gather, StructureCorrection

torch.set_num_threads(2)


class Tests(unittest.TestCase):
    """索引、递推、关闭一致性和恢复。"""

    def test_indices(self):
        """手工索引对应各自batch，后阶段收集前阶段描述符。"""
        values = torch.arange(24).reshape(2, 3, 4)
        indices = torch.tensor([[[2, 0]], [[0, 1]]])
        result = gather(values, indices)
        torch.testing.assert_close(result[0, 0, 0], values[0, 2])
        torch.testing.assert_close(result[1, 0, 0], values[1, 0])

    def test_cross_stage_dependency(self):
        """相同组特征/空间，改变前阶段描述符会改变结构修正。"""
        block = StructureCorrection(8)
        xy = torch.rand(2, 5, 2)
        indices = torch.tensor([[[0, 1, 2]], [[1, 2, 3]]])
        grouped = torch.rand(2, 1, 3, 8)
        zero = torch.zeros(2, 5, 4)
        a = block(grouped, xy, zero, indices)[0]
        b = block(grouped, xy, zero + .3, indices)[0]
        self.assertGreater((a - b).abs().sum().item(), 0)

    def test_full_backward_restore_no_leakage(self):
        """完整骨干反传、严格加载、eval单条尾batch和重复输入一致。"""
        model = make_model('pdsa', tiny=True)
        x = torch.rand(2, 4, 128)
        model(x).square().mean().backward()
        for stage in model.pdsa_blocks:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in stage.parameters()))
        other = make_model('pdsa', tiny=True)
        other.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        model.eval(); other.eval()
        torch.manual_seed(42); a = model(x[:1])
        torch.manual_seed(42); b = other(x[:1])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.manual_seed(42); c = model(x[:1])
        torch.testing.assert_close(a, c, rtol=0, atol=0)
        self.assertTrue(all(g.pdsa_indices is None for g in model.local_grouper_list))


if __name__ == '__main__':
    unittest.main(verbosity=2)
