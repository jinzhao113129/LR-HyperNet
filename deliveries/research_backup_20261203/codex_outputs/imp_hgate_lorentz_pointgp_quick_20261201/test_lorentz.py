"""Lorentz替换的几何约束、计算等价性、接入位置和端到端恢复测试。"""
from __future__ import annotations

import copy
import unittest

import torch
from torch import nn

from run import make_model, model_loss, rng_state, restore_rng, ema_update
from FECNet import FECNet
from lorentz_interaction import (lift, midpoint, tangent_origin, focused,
                                 linear_attention, LorentzLinear, LorentzInteraction)

torch.set_num_threads(2)


def events():
    """生成合法小事件批次。"""
    x = torch.rand(2, 4, 128)
    x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
    return x


class LorentzTests(unittest.TestCase):
    """不把普通距离加权冒充流形内特征变换。"""

    def test_lift_and_htc_manifold_constraint(self):
        """HTC处理完整Lorentz坐标，输出保持未来向流形约束。"""
        c = torch.tensor(.4, dtype=torch.float64)
        x = lift(torch.randn(2, 8, 6, dtype=torch.float64), c)
        layer = LorentzLinear(6, 4).double()
        y = layer(x, c)
        torch.testing.assert_close(y[..., :1].square() - y[..., 1:].square().sum(-1, keepdim=True),
                                   torch.full_like(y[..., :1], 2.5), rtol=1e-12, atol=1e-12)
        self.assertEqual(layer.linear.in_features, 7)
        self.assertTrue((y[..., 0] > 0).all())

    def test_lorentz_midpoint(self):
        """中点闭合，等点返回自身，交换参数结果相同。"""
        c = torch.tensor(.4, dtype=torch.float64)
        a, b = [lift(torch.randn(2, 5, 4, dtype=torch.float64), c) for _ in range(2)]
        y = midpoint(a, b, c)
        torch.testing.assert_close(y[..., 0].square() - y[..., 1:].square().sum(-1),
                                   torch.full_like(y[..., 0], 2.5))
        torch.testing.assert_close(midpoint(a, a, c), a)
        torch.testing.assert_close(y, midpoint(b, a, c))

    def test_origin_log_analytic_and_zero_gradient(self):
        """核对asinh解析式与原点有限梯度，避免acosh(1)奇点。"""
        c = torch.tensor(.4, dtype=torch.float64)
        space = torch.tensor([0., 0., 2., 0.], dtype=torch.float64).reshape(2, 2).requires_grad_()
        y = tangent_origin(lift(space, c), c)
        expected = torch.asinh(2 * c.sqrt()) / c.sqrt()
        torch.testing.assert_close(y[1, 0], expected)
        y.sum().backward()
        self.assertTrue(torch.isfinite(space.grad).all())

    def test_linear_equals_dense_forward_and_backward(self):
        """独立N×N显式公式核对线性重排及Q/K/V梯度；正式前向不建该矩阵。"""
        q, k, v = [(torch.rand(2, 3, 9, 4, dtype=torch.float64) + .1).requires_grad_()
                   for _ in range(3)]
        actual = linear_attention(q, k, v)
        scores = q @ k.transpose(-1, -2)
        expected = scores @ v / scores.sum(-1, keepdim=True)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        grad_a = torch.autograd.grad(actual.square().sum(), (q, k, v), retain_graph=True)
        grad_b = torch.autograd.grad(expected.square().sum(), (q, k, v))
        for a, b in zip(grad_a, grad_b):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)

    def test_permutation_equivariance(self):
        """中心置换只置换输出，模块不依赖输入行号。"""
        model = LorentzInteraction(12, 8, 2).eval()
        x, order = torch.randn(2, 12, 13), torch.randperm(13)
        torch.testing.assert_close(model(x)[:, :, order], model(x[:, :, order]), atol=1e-6, rtol=1e-5)

    def test_curvature_fixed_and_has_effect(self):
        """AdamW不衰减buffer曲率；改变几何后输出确实变化，不是exp/log恒等。"""
        model = LorentzInteraction(12, 8, 2)
        data = torch.randn(2, 12, 7)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.5)
        for _ in range(3):
            optimizer.zero_grad()
            model(data).square().mean().backward()
            optimizer.step()
        self.assertEqual(model.curvature.item(), torch.tensor(.4).item())
        first = model(data).detach()
        with torch.no_grad():
            model.curvature.fill_(1.)
        self.assertGreater((model(data) - first).abs().max(), 1e-5)

    def test_degenerate_tokens_finite(self):
        """单中心、全零输入和一致中心有有限前反向。"""
        for count in (1, 9):
            model = LorentzInteraction(12, 8, 2)
            data = torch.zeros(2, 12, count, requires_grad=True)
            output = model(data)
            output.sum().backward()
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue(torch.isfinite(data.grad).all())

    def test_actual_replacement_and_both_fourier_preserved(self):
        """真实网络两段FFT各跑3次，原末层global分支已删除，两路早层不变。"""
        model = make_model('lorentz_replace', tiny=True)
        self.assertIsInstance(model.group_conv_list[-1], nn.Identity)
        self.assertIsInstance(model.bn_global_list[-1], nn.Identity)
        calls = dict(spatial=0, temporal=0, replacement=0, early_global=0)
        def hook(name):
            def count(*args):
                calls[name] += 1
            return count
        handles = []
        for name, modules in [('spatial', model.fft_sptaial_list), ('temporal', model.fft_temporal_list),
                              ('early_global', list(model.group_conv_list)[:-1])]:
            handles += [m.register_forward_hook(hook(name)) for m in modules]
        handles.append(model.lorentz_global.register_forward_hook(hook('replacement')))
        logits = model(events())
        model_loss(model, logits, torch.tensor([1, 4])).backward()
        for handle in handles:
            handle.remove()
        self.assertEqual(calls, dict(spatial=3, temporal=3, replacement=1, early_global=2))
        self.assertEqual(logits.shape, (2, 101))
        for name in ('query', 'key', 'value'):
            layer = getattr(model.lorentz_global, name).linear
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
            self.assertGreater(layer.weight.grad[:, 0].abs().sum(), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_disabled_rng_parameters_and_forward(self):
        """默认off与显式off状态/RNG/前向逐位一致；旧原件回归另测。"""
        groups = [96, 48, 24, 12]
        torch.manual_seed(3)
        a = FECNet(101, group_number=groups).eval()
        next_a = torch.rand(3)
        torch.manual_seed(3)
        b = FECNet(101, group_number=groups, lorentz_global='off').eval()
        next_b = torch.rand(3)
        self.assertFalse(hasattr(a, 'lorentz_global'))
        torch.testing.assert_close(next_a, next_b, rtol=0, atol=0)
        x = events()
        torch.manual_seed(4)
        y = a(x)
        torch.manual_seed(4)
        torch.testing.assert_close(y, b(x), rtol=0, atol=0)

    def test_conflicting_interventions_rejected(self):
        """不把门控/CSA/双曲并行分支与替换模块无意混跑。"""
        for flag in ('use_hyperbolic_gate', 'use_fca_gate', 'use_cross_space_attention', 'use_hyperbolic_fusion'):
            with self.assertRaises(ValueError):
                FECNet(101, group_number=[96, 48, 24, 12], lorentz_global='linear', **{flag: True})

    def test_tail_batch_and_strict_reload(self):
        """单条尾batch正常评估，严格载入后同种子逐位一致。"""
        model = make_model('lorentz_replace', tiny=True).eval()
        other = make_model('lorentz_replace', tiny=True).eval()
        other.load_state_dict(model.state_dict(), strict=True)
        x = events()[:1]
        torch.manual_seed(3)
        first = model(x)
        torch.manual_seed(3)
        torch.testing.assert_close(first, other(x), rtol=0, atol=0)

    def test_full_optimizer_ema_rng_next_step(self):
        """真实替换网络恢复后下一步参数/EMA逐位一致。"""
        torch.manual_seed(7)
        model = make_model('lorentz_replace', tiny=True).train()
        ema = copy.deepcopy(model).eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        x, labels = events(), torch.tensor([3, 8])
        model_loss(model, model(x), labels).backward()
        optimizer.step()
        ema_update(ema, model)
        states = [copy.deepcopy(o.state_dict()) for o in (model, optimizer, ema)]
        rng = rng_state()
        optimizer.zero_grad(set_to_none=True)
        model_loss(model, model(x), labels).backward()
        optimizer.step()
        ema_update(ema, model)
        restored = make_model('lorentz_replace', tiny=True).train()
        restored_ema = copy.deepcopy(restored).eval()
        opt = torch.optim.AdamW(restored.parameters(), lr=.001)
        for obj, state in zip((restored, opt, restored_ema), states):
            obj.load_state_dict(state)
        restore_rng(rng)
        model_loss(restored, restored(x), labels).backward()
        opt.step()
        ema_update(restored_ema, restored)
        for a, b in ((model, restored), (ema, restored_ema)):
            for key, value in a.state_dict().items():
                torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
