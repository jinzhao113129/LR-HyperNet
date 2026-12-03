"""辅助监督CPU验证。"""
import copy
import unittest
import torch
from run import make_model, model_loss, smoothed_ce

torch.set_num_threads(2)


class Tests(unittest.TestCase):
    """监督、梯度、推理旁路和严格加载。"""

    def test_training_loss_and_gradients(self):
        """两阶段预测整条样本，固定总权重0.1，辅助头和骨干均有梯度。"""
        model = make_model('aux', tiny=True)
        x, labels = torch.rand(2, 4, 128), torch.tensor([1, 3])
        logits = model(x)
        self.assertEqual(len(model.auxiliary_logits), 2)
        self.assertTrue(all(z.shape == (2, 101) for z in model.auxiliary_logits))
        expected = smoothed_ce(logits, labels) + .05 * sum(
            smoothed_ce(z, labels) for z in model.auxiliary_logits)
        loss = model_loss(model, logits, labels)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.aux_heads.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in model.named_parameters() if not n.startswith('aux_heads.')))

    def test_eval_identical_and_heads_not_called(self):
        """对齐基础权重后推理逐位一致，单条尾batch不调用辅助头。"""
        base = make_model('muon', tiny=True).eval()
        model = make_model('aux', tiny=True).eval()
        state = model.state_dict()
        state.update(base.state_dict())
        model.load_state_dict(state, strict=True)
        def fail(*args):
            raise AssertionError('辅助头不应在eval执行')
        for head in model.aux_heads:
            head.register_forward_hook(fail)
        x = torch.rand(1, 4, 128)
        torch.manual_seed(42); a = base(x)
        torch.manual_seed(42); b = model(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertIsNone(model.auxiliary_logits)

    def test_strict_restore_and_cache_reset(self):
        """训练后缓存不进入checkpoint，eval清空，不污染下一批样本。"""
        model = make_model('aux', tiny=True)
        x = torch.rand(2, 4, 128)
        model(x)
        other = make_model('aux', tiny=True)
        other.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        model.eval(); other.eval()
        torch.manual_seed(3); a = model(x)
        torch.manual_seed(3); b = other(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertIsNone(model.auxiliary_logits)


if __name__ == '__main__':
    unittest.main(verbosity=2)
