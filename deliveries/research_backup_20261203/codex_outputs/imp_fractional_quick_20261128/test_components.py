"""新组件公式、时间因果、参考实现、梯度与严格恢复的CPU测试。"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import unittest
import torch
from torch import nn
from components import (ComponentFeatures, FractionalInitialLIF, MembraneAttention,
                        TemporalDifference, configure, lif_states)
from imp_branch import IMPFeatures, InitialPotentialLIF
from run import make_model, model_loss

torch.set_num_threads(2)


def load_reference(relative: str):
    """按冻结本地源码路径导入无外部依赖的官方模块。"""
    path = Path(__file__).parent / 'reference' / relative
    spec = importlib.util.spec_from_file_location('reference_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ComponentTests(unittest.TestCase):
    """不能以小输入通过替代10240点GPU验收。"""

    def test_tdm_reference_identity_causality_and_gradient(self):
        """逐通道公式对齐官方，零系数恒等、无未来泄漏且系数可学习。"""
        reference = load_reference('ripe/ripe_mambaspike/modules/tdm.py')
        x = torch.randn(5, 2, 3, 4, 4, requires_grad=True)
        block = TemporalDifference(3)
        torch.testing.assert_close(block(x), x, rtol=0, atol=0)
        with torch.no_grad():
            block.coefficient.copy_(torch.tensor([-.2, .3, .7]))
        expected = reference.temporal_decoupled_modulation(
            x.transpose(0, 1), block.coefficient).transpose(0, 1)
        torch.testing.assert_close(block(x), expected, rtol=0, atol=0)
        changed = x.detach().clone()
        changed[3:] += 100
        torch.testing.assert_close(block(x)[:3], block(changed)[:3], rtol=0, atol=0)
        block(x).square().mean().backward()
        self.assertGreater(block.coefficient.grad.abs().sum().item(), 0)

    def test_fractional_alpha_one_and_reset_independence(self):
        """阶数1恢复原IMP，重复调用和拆分batch没有跨样本历史。"""
        original = InitialPotentialLIF(2, 3)
        node = FractionalInitialLIF(copy.deepcopy(original), 1.)
        x = torch.randn(16, 2, 2, 3, 3) * 2
        torch.testing.assert_close(node(x), original(x), rtol=0, atol=0)
        torch.testing.assert_close(node(x), node(x), rtol=0, atol=0)
        split = torch.cat([node(x[:, :1]), node(x[:, 1:])], dim=1)
        torch.testing.assert_close(node(x), split, rtol=0, atol=0)

    def test_fractional_matches_independent_l1_reference(self):
        """用非增量系数形式独立验证非零初值、完整历史及局部软重置。"""
        import math
        node = FractionalInitialLIF(InitialPotentialLIF(1, 1), .5)
        with torch.no_grad():
            node.initial.fill_(.5)
        values = [2., .1, 2.5, -.2, 1.7, .4, 2., .5]
        states, expected = [.5], []
        for n, value in enumerate(values, 1):
            a = lambda k: (k + 1) ** .5 - k ** .5
            history = a(n - 1) * states[0]
            for j in range(1, n):
                history += (a(n - j - 1) - a(n - j)) * states[j]
            charged = history + math.gamma(1.5) * (value - states[-1]) / 2
            spike = float(charged >= 1.)
            states.append(charged - spike)
            expected.append(spike)
        x = torch.tensor(values).reshape(-1, 1, 1, 1, 1).requires_grad_()
        torch.testing.assert_close(node(x).flatten(), torch.tensor(expected), rtol=0, atol=0)
        node(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(node.initial.grad.abs().sum().item(), 0)
        self.assertNotIn('alpha', dict(node.named_parameters()))
        optimizer = torch.optim.AdamW(node.parameters(), lr=.01, weight_decay=.1)
        for _ in range(3):
            optimizer.zero_grad()
            node(x.detach()).sum().backward()
            optimizer.step()
        self.assertEqual(float(node.alpha), .5)

    def test_fractional_long_memory_and_causality(self):
        """中间状态相同仍能分辨早期历史，且未来输入不改过去输出。"""
        node = FractionalInitialLIF(InitialPotentialLIF(1, 1), .5)
        with torch.no_grad():
            node.initial.fill_(.5)
        x = torch.ones(16, 2, 1, 1, 1, requires_grad=True) * .1
        x.retain_grad()
        node(x)[-1].sum().backward()
        self.assertGreater(x.grad[0].abs().sum().item(), 0)
        changed = x.detach().clone()
        changed[8:] = 5
        torch.testing.assert_close(node(x)[:8], node(changed)[:8], rtol=0, atol=0)

    def test_lif_trace_is_original_forward_and_pre_reset(self):
        """暴露重置前膜电位不改变原脉冲和初值梯度。"""
        first = InitialPotentialLIF(1, 1)
        second = copy.deepcopy(first)
        x = torch.full((4, 2, 1, 1, 1), 2.)
        spikes, potential = lif_states(first, x)
        torch.testing.assert_close(spikes, second(x), rtol=0, atol=0)
        expected = ((first.initial + 2) / 2).expand_as(potential[0])
        torch.testing.assert_close(potential[0], expected)
        spikes.sum().backward()
        second(x).sum().backward()
        torch.testing.assert_close(first.initial.grad, second.initial.grad, rtol=0, atol=0)

    def test_dsmpa_official_reference_and_gradients(self):
        """与官方实现对齐前向及输入梯度，首步零历史为恒等。"""
        reference = load_reference('ripe/ripe_mambaspike/layers/attention.py').DSMPA(3)
        block = MembraneAttention(3)
        reference.load_state_dict(block.state_dict(), strict=True)
        membrane = torch.randn(5, 2, 3, 4, 4, requires_grad=True)
        spikes = torch.randint(0, 2, membrane.shape).float().requires_grad_()
        x = torch.randn_like(membrane, requires_grad=True)
        output, attention = block(membrane, spikes, x)
        inputs = [v.detach().transpose(0, 1).contiguous().requires_grad_()
                  for v in (membrane, spikes, x)]
        expected, expected_attention = reference(*inputs)
        torch.testing.assert_close(output, expected.transpose(0, 1))
        torch.testing.assert_close(attention, expected_attention.transpose(0, 1))
        output.square().sum().backward()
        expected.square().sum().backward()
        for actual, other in zip((membrane, spikes, x), inputs):
            torch.testing.assert_close(actual.grad, other.grad.transpose(0, 1))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in block.parameters()))
        unchanged, weights = block(membrane.detach(), torch.zeros_like(spikes), x.detach())
        torch.testing.assert_close(unchanged, x, rtol=0, atol=0)
        self.assertEqual(weights.abs().sum().item(), 0)

    def test_dsmpa_uniform_kernel_and_sample_isolation(self):
        """零Q/K时手算空间均值权重；batch重排不串记录。"""
        block = MembraneAttention(2)
        with torch.no_grad():
            block.W_Q.weight.zero_()
            block.W_K.weight.zero_()
        membrane = torch.randn(3, 2, 2, 2, 2)
        previous = torch.randn_like(membrane)
        x = torch.randn_like(membrane)
        output, attention = block(membrane, previous, x)
        value = block.W_V(previous.flatten(0, 1)).reshape_as(previous)
        expected = value.mean((-2, -1), keepdim=True) * 8 / (8 + 1e-5)
        torch.testing.assert_close(attention, expected.expand_as(attention))
        permuted, _ = block(membrane.flip(1), previous.flip(1), x.flip(1))
        torch.testing.assert_close(output, permuted.flip(1))

    def test_shared_initialization_zero_tdm_and_module_counts(self):
        """新因素不改变原骨干初值；TDM零系数全分支逐位一致。"""
        torch.manual_seed(42)
        baseline = make_model('dual', tiny=True).eval()
        baseline_rng = torch.get_rng_state()
        for variant in ('tdm', 'fractional', 'dsmpa'):
            torch.manual_seed(42)
            model = make_model(variant, tiny=True).eval()
            torch.testing.assert_close(torch.get_rng_state(), baseline_rng, rtol=0, atol=0)
            state = model.state_dict()
            for key, value in baseline.state_dict().items():
                torch.testing.assert_close(state[key], value, rtol=0, atol=0)
            self.assertEqual(len(model.snn.tdm), 8 if variant == 'tdm' else 0)
            self.assertEqual(len(model.snn.attentions), 3 if variant == 'dsmpa' else 0)
            self.assertEqual(sum(isinstance(m, FractionalInitialLIF) for m in model.modules()),
                             8 if variant == 'fractional' else 0)
        x = torch.randn(16, 2, 2, 16, 16)
        adapted = ComponentFeatures(copy.deepcopy(baseline.snn), 'tdm').eval()
        torch.testing.assert_close(adapted(x), baseline.snn(x), rtol=0, atol=0)

    def test_new_variant_optimizer_scheduler_ema_resume(self):
        """三个新配置分别恢复AdamW/调度器/EMA和随机流，下一步更新一致。"""
        from types import SimpleNamespace
        import tempfile
        from run import ema_update, restore_training, rng_state
        for variant in ('tdm', 'fractional', 'dsmpa'):
            torch.manual_seed(42)
            model = make_model(variant, tiny=True)
            ema = copy.deepcopy(model).eval()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
            x = torch.rand(2, 4, 128)
            x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
            model_loss(model, model(x), torch.tensor([1, 2])).backward()
            optimizer.step()
            ema_update(ema, model)
            scheduler.step()
            payload = dict(model=model.state_dict(), ema=ema.state_dict(),
                           optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                           rng=rng_state(), epoch=3, best_acc=10., no_improve=2,
                           identity={'job': variant})
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'last.pth'
                torch.save(payload, path)
                expected_random = torch.rand(4)
                other = make_model(variant, tiny=True)
                other_ema = copy.deepcopy(other).eval()
                other_optimizer = torch.optim.AdamW(other.parameters(), lr=.1)
                other_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(other_optimizer, 100)
                state = restore_training(SimpleNamespace(resume=path), {'job': variant}, other,
                                         other_optimizer, other_scheduler, other_ema)
                self.assertEqual(state, (4, 10., 2))
                torch.testing.assert_close(torch.rand(4), expected_random, rtol=0, atol=0)
                self.assertEqual(other_scheduler.state_dict(), scheduler.state_dict())
                for key, value in ema.state_dict().items():
                    torch.testing.assert_close(value, other_ema.state_dict()[key], rtol=0, atol=0)
                for target, opt in ((model, optimizer), (other, other_optimizer)):
                    torch.manual_seed(19)
                    opt.zero_grad()
                    model_loss(target, target(x), torch.tensor([1, 2])).backward()
                    opt.step()
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)

    def test_each_component_end_to_end_restore_and_backward(self):
        """真实小点数SECNet双路反传与AdamW/RNG严格恢复；不替代GPU冒烟。"""
        for variant in ('tdm', 'fractional', 'dsmpa'):
            torch.manual_seed(42)
            model = make_model(variant, tiny=True)
            x = torch.rand(2, 4, 128)
            x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            output = model(x)
            loss = model_loss(model, output, torch.tensor([2, 8]))
            loss.backward()
            for prefix in ('secnet.', 'snn.', 'fusion_head.'):
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for n, p in model.named_parameters() if n.startswith(prefix)))
            if variant != 'fractional':
                token = '.tdm.' if variant == 'tdm' else '.attentions.'
                self.assertTrue(any(token in n and p.grad is not None and p.grad.abs().sum() > 0
                                    for n, p in model.named_parameters()))
            optimizer.step()
            model.eval()
            model.temporal_logits = None
            other = make_model(variant, tiny=True).eval()
            other.load_state_dict(model.state_dict(), strict=True)
            rng = torch.get_rng_state()
            first = model(x[:1])
            torch.set_rng_state(rng)
            torch.testing.assert_close(first, other(x[:1]), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
