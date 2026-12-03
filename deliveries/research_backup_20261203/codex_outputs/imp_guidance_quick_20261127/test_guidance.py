"""时间步引导CPU检查，不做真实数据训练。"""
import unittest
import torch
from temporal_guidance import guidance_loss


class Tests(unittest.TestCase):
    """零差异、方向、drop边界与随机重放。"""

    def test_identical_zero(self):
        """所有步相同预测，KL近似零。"""
        x = torch.randn(1, 2, 5).expand(16, -1, -1)
        self.assertLess(abs(guidance_loss(x).item()), 1e-6)

    def test_teacher_direction(self):
        """两步时后一步仅做detach教师，只有前一步获得该损失梯度。"""
        x = torch.randn(2, 2, 5, requires_grad=True)
        guidance_loss(x).backward()
        self.assertGreater(x.grad[0].abs().sum().item(), 0)
        self.assertEqual(x.grad[1].abs().sum().item(), 0)

    def test_drop_max_and_mean(self):
        """全drop仍保留最大；不drop等于全部KL平均。"""
        x = torch.randn(5, 2, 6)
        loss = torch.nn.functional.kl_div((x[:-1]/2).log_softmax(-1),
                 (x[1:]/2).softmax(-1), reduction='none').sum(-1).mean(-1)*4
        torch.testing.assert_close(guidance_loss(x, discard_probability=1), loss.max())
        torch.testing.assert_close(guidance_loss(x, discard_probability=0), loss.mean())

    def test_rng_replay(self):
        """保存随机状态后可重放drop选择。"""
        x = torch.randn(16, 2, 101)
        state = torch.get_rng_state()
        a = guidance_loss(x)
        torch.set_rng_state(state)
        torch.testing.assert_close(a, guidance_loss(x), rtol=0, atol=0)

    def test_full_dual_integration(self):
        """新损失接入真实缩小双路，有限反传、严格恢复及相同推理路径。"""
        from run import make_model, model_loss
        torch.set_num_threads(2)
        model = make_model('guidance', tiny=True)
        self.assertTrue(model.use_temporal_guidance)
        x = torch.rand(2, 4, 128)
        x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
        loss = model_loss(model, model(x), torch.tensor([1, 2]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.snn.parameters()))
        baseline = make_model('dual', tiny=True).eval()
        baseline.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        torch.manual_seed(42); a = model(x[:1])
        torch.manual_seed(42); b = baseline(x[:1])
        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
