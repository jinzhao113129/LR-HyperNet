"""三组件的独立公式、跨样本隔离、真实双路梯度和续训验收。"""
from __future__ import annotations

import copy
import unittest
import torch
from torch import nn
from components import (TemporalCrossAttention, DualTemporalAttention,
                        inhibitory_score, block_attention, install_component)
from run import make_model, model_loss, rng_state, restore_rng

torch.set_num_threads(2)
VARIANTS = ('dta', 'fflidiff', 'statten')


def points(batch: int = 2, count: int = 128) -> torch.Tensor:
    """生成合法事件，用于真实网络CPU验证而非准确率评价。"""
    value = torch.rand(batch, 4, count)
    value[:, 3] = (value[:, 3] > .5).float() * 2 - 1
    return value


class FormulaTests(unittest.TestCase):
    """不只检查形状，核对独立表达式与前后向数值。"""

    def test_cross_attention_explicit(self):
        """用显式conv1d和广播复核T-XA核宽及两种轴向处理。"""
        mod = TemporalCrossAttention(4, 8).double()
        x = torch.randn(2, 4, 8, 3, 2, dtype=torch.double)
        p = x.mean((-2, -1))
        a = torch.nn.functional.conv1d(p, mod.conv_t.weight, padding='same').sigmoid()
        b = torch.nn.functional.conv1d(p.transpose(1, 2), mod.conv_c.weight,
                                       padding='same').transpose(1, 2).sigmoid()
        expected = (x + (a * mod.scale_t)[..., None, None])
        expected = expected * (x + (b * mod.scale_c)[..., None, None])
        torch.testing.assert_close(mod(x), expected)

    def test_dta_gate_bounds_and_two_inputs(self):
        """权重处于0/1内、不能将控制输入误当成脉冲输出。"""
        mod = DualTemporalAttention(4, steps=4).eval()
        x = torch.randn(4, 2, 4, 3, 3)
        y = mod(x, torch.ones_like(x))
        self.assertTrue(((y >= 0) & (y <= 1)).all())
        torch.testing.assert_close(mod(x, torch.zeros_like(x)), torch.zeros_like(x))
        self.assertFalse(torch.equal(y, mod(x + 1, torch.ones_like(x))))
        with self.assertRaises(ValueError):
            mod(x[:2], x[:2])

    def test_ff_sign_and_head_split(self):
        """兴奋/抑制对调应翻转符号，等量响应必须抵消。"""
        q = torch.tensor([3., 4., 1., 2., 5., 6., 2., 3.]).reshape(1, 1, 8, 1)
        torch.testing.assert_close(inhibitory_score(q, 2).flatten(), torch.tensor([4., 6.]))
        swapped = q.reshape(1, 1, 2, 4, 1).roll(2, 3).reshape_as(q)
        torch.testing.assert_close(inhibitory_score(swapped, 2), -inhibitory_score(q, 2))
        torch.testing.assert_close(inhibitory_score(torch.ones_like(q), 2),
                                   torch.zeros(1, 1, 2, 1))

    def test_st_explicit_quadratic_reference_and_gradient(self):
        """只在小张量建立TN平方参考，核对分块矩阵乘法及梯度。"""
        q, k, v = [torch.randn(4, 2, 8, 3, dtype=torch.double, requires_grad=True)
                   for _ in range(3)]
        actual = block_attention(q, k, v, heads=2, block=2)
        expected = torch.zeros_like(q)
        for start in (0, 2):
            for b in range(2):
                for head in range(2):
                    sl = slice(head * 4, (head + 1) * 4)
                    mats = [z[start:start+2, b, sl].permute(0, 2, 1).reshape(6, 4)
                            for z in (q, k, v)]
                    value = (mats[0] @ mats[1].T) @ mats[2] / 6
                    expected[start:start+2, b, sl] = value.reshape(2, 3, 4).transpose(1, 2)
        torch.testing.assert_close(actual, expected)
        weights = torch.randn_like(actual)
        ga = torch.autograd.grad((actual * weights).sum(), (q, k, v), retain_graph=True)
        gb = torch.autograd.grad((expected * weights).sum(), (q, k, v))
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b)

    def test_st_cross_time_and_block_isolation(self):
        """同块另一时刻能影响输出，后续块和另一条样本不能影响该输出。"""
        q, k, v = [torch.ones(8, 2, 8, 2) for _ in range(3)]
        before = block_attention(q, k, v)
        v[1, 0] *= 2
        changed = block_attention(q, k, v)
        self.assertFalse(torch.equal(before[0, 0], changed[0, 0]))
        torch.testing.assert_close(before[4:, 0], changed[4:, 0])
        torch.testing.assert_close(before[:, 1], changed[:, 1])

    def test_st_block1_and_permutations(self):
        """块1等于逐时刻空间注意力；空间置换等变，非法划分拒绝。"""
        q, k, v = [torch.randn(4, 1, 8, 5) for _ in range(3)]
        actual = block_attention(q, k, v, heads=1, block=1)
        expected = torch.stack([(a.T @ (b @ c.T) / 5).T
                                for a, b, c in zip(q[:, 0], k[:, 0], v[:, 0])])[:, None]
        torch.testing.assert_close(actual, expected)
        order = torch.tensor([4, 2, 0, 3, 1])
        shuffled = block_attention(q[..., order], k[..., order], v[..., order], heads=1)
        torch.testing.assert_close(shuffled, block_attention(q, k, v, heads=1)[..., order])
        with self.assertRaises(ValueError):
            block_attention(q[:3], k[:3], v[:3])


class IntegrationTests(unittest.TestCase):
    """每项分别使用真实小输入双分支，正式128网格另测前向。"""

    def test_off_and_shared_initialization_rng(self):
        """off逐位一致；新增参数初始化不改变共享初值及主随机流。"""
        torch.manual_seed(42)
        base = make_model('sdna_hgate_dual', tiny=True, component='off')
        state = torch.get_rng_state().clone()
        self.assertIs(install_component(base, 'off'), base)
        for variant in VARIANTS:
            torch.manual_seed(42)
            mod = make_model('sdna_hgate_dual', tiny=True, component=variant)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            for name, value in mod.state_dict().items():
                original = name.replace('.ssa.base.', '.ssa.')
                if original in base.state_dict():
                    torch.testing.assert_close(value, base.state_dict()[original], rtol=0, atol=0)

    def test_actual_backward_all_variants(self):
        """两个骨干、融合头和新算子均有有限非零梯度，参数不懒创建。"""
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(42)
                model = make_model('sdna_hgate_dual', tiny=True, component=variant)
                ids = {id(p) for p in model.parameters()}
                logits = model(points())
                model_loss(model, logits, torch.tensor([1, 7])).backward()
                self.assertEqual(tuple(logits.shape), (2, 101))
                self.assertEqual(tuple(model.temporal_logits.shape), (16, 2, 101))
                for prefix in ('secnet.', 'snn.', 'fusion_head.'):
                    self.assertTrue(any(n.startswith(prefix) and p.grad is not None
                                        and p.grad.abs().sum() > 0 for n, p in model.named_parameters()))
                self.assertEqual(ids, {id(p) for p in model.parameters()})
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))
                gradient_names = [n for n, p in model.named_parameters()
                                  if p.grad is not None and p.grad.abs().sum() > 0]
                marker = '.component.' if variant == 'dta' else '.ssa.base.q_conv.'
                self.assertTrue(any(marker in n for n in gradient_names), gradient_names)

    def test_eval_tail_batch_reload_and_no_state_carry(self):
        """跨调用无残留、单条尾batch可用、重载加相同FPS种子一致。"""
        data = points(1)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = make_model('sdna_hgate_dual', tiny=True, component=variant).eval()
                other = copy.deepcopy(model)
                other.load_state_dict(model.state_dict(), strict=True)
                torch.manual_seed(8)
                y = model(data)
                model(points(1))
                torch.manual_seed(8)
                torch.testing.assert_close(y, model(data), rtol=0, atol=0)
                torch.manual_seed(8)
                torch.testing.assert_close(y, other(data), rtol=0, atol=0)

    def test_optimizer_scheduler_rng_resume(self):
        """真实网络训练一步后恢复全部状态，下一步参数和LR接续一致。"""
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(4)
                a = make_model('sdna_hgate_dual', tiny=True, component=variant)
                opt = torch.optim.AdamW(a.parameters(), lr=.001, weight_decay=.0001)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
                data, labels = points(), torch.tensor([1, 2])
                model_loss(a, a(data), labels).backward(); opt.step(); sch.step()
                saved = copy.deepcopy((a.state_dict(), opt.state_dict(), sch.state_dict(), rng_state()))
                b = make_model('sdna_hgate_dual', tiny=True, component=variant)
                b.load_state_dict(saved[0], strict=True)
                optb = torch.optim.AdamW(b.parameters(), lr=.001, weight_decay=.0001)
                schb = torch.optim.lr_scheduler.CosineAnnealingLR(optb, 100)
                optb.load_state_dict(saved[1]); schb.load_state_dict(saved[2])
                for model, optimizer, scheduler in [(a, opt, sch), (b, optb, schb)]:
                    restore_rng(copy.deepcopy(saved[3])); optimizer.zero_grad(set_to_none=True)
                    model_loss(model, model(data), labels).backward()
                    optimizer.step(); scheduler.step()
                self.assertEqual(sch.get_last_lr(), schb.get_last_lr())
                for name, value in a.state_dict().items():
                    torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
