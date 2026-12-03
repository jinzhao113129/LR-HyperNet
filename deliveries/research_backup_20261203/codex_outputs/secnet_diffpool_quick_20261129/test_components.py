"""单路三组件的数学、数据隔离、梯度及严格续训CPU验证。"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from components import (DynamicErf, DifferentialNeighborPool, AdaptiveSpectralFilter,
                        component_diagnostics)
from run import make_model, model_loss, rng_state, restore_rng, ema_update, source_identity

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
VARIANTS = ('diffpool', 'derf', 'asb')


def points(batch: int = 2, count: int = 128) -> torch.Tensor:
    """生成合法事件，不用于准确率估计。"""
    value = torch.rand(batch, 4, count)
    value[:, 3] = (value[:, 3] > .5).float() * 2 - 1
    return value


def author_class(filename: str, classname: str) -> type:
    """仅从已冻结参考文件提取类，不导入训练器或安装额外依赖。"""
    tree = ast.parse((ROOT / 'reference' / filename).read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == classname)
    scope = dict(torch=torch, nn=nn, trunc_normal_=nn.init.trunc_normal_,
                 args=type('Args', (), dict(adaptive_filter=True))())
    exec(compile(ast.Module(body=[cls], type_ignores=[]), filename, 'exec'), scope)
    return scope[classname]


class FormulaTests(unittest.TestCase):
    """原式或独立参考核对，不以形状通过代替正确性。"""

    def test_derf_author_forward_and_gradients(self):
        """与作者逐点Derf比较前向及输入梯度，只有布局不同。"""
        ours = DynamicErf(7).double()
        ref = author_class('derf.py', 'Dynamic_erf')(7, True).double()
        ref.load_state_dict(ours.state_dict())
        x = torch.randn(2, 7, 9, dtype=torch.double, requires_grad=True)
        y = ours(x); expected = ref(x.transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(y, expected)
        g1 = torch.autograd.grad(y.square().mean(), x, retain_graph=True)[0]
        g2 = torch.autograd.grad(expected.square().mean(), x)[0]
        torch.testing.assert_close(g1, g2)

    def test_derf_batch_independence_and_modes(self):
        """逐点Derf的单独/拼批以及train/eval输出相同。"""
        mod = DynamicErf(4)
        x = torch.randn(3, 4, 6)
        y = mod(x)
        torch.testing.assert_close(y, torch.cat([mod(row[None]) for row in x]))
        torch.testing.assert_close(y, mod.eval()(x), rtol=0, atol=0)

    def test_derf_gradcheck(self):
        """平滑erf的真实导数通过数值差分。"""
        torch.autograd.gradcheck(DynamicErf(2).double(),
                                 (torch.randn(1, 2, 3, dtype=torch.double, requires_grad=True),))

    def test_diff_explicit_formula_and_gradient(self):
        """双softmax差、可学习lambda、RMS按独立公式核对梯度。"""
        mod = DifferentialNeighborPool(6, head_dim=3).double()
        x = torch.randn(2, 4, 6, dtype=torch.double, requires_grad=True)
        q = mod.q_proj(x.mean(1)).chunk(2, -1)
        k = mod.k_proj(x).chunk(2, -1)
        a = [(xq[:, None] * xk).sum(-1).div(3 ** .5).softmax(-1) for xq, xk in zip(q, k)]
        lam = torch.exp((mod.lambda_q1 * mod.lambda_k1).sum())
        lam = lam - torch.exp((mod.lambda_q2 * mod.lambda_k2).sum()) + mod.lambda_init
        expected = sum((a[0] - lam * a[1])[:, j, None] * x[:, j] for j in range(4))
        expected = expected / torch.sqrt(expected.square().mean(-1, keepdim=True) + 1e-5)
        expected = expected * mod.rms_weight * (1 - mod.lambda_init)
        actual = mod(x)
        torch.testing.assert_close(actual, expected)
        for ga, gb in zip(torch.autograd.grad(actual.square().sum(), (x, mod.q_proj.weight), retain_graph=True),
                          torch.autograd.grad(expected.square().sum(), (x, mod.q_proj.weight))):
            torch.testing.assert_close(ga, gb)

    def test_diff_signed_weights_and_permutation(self):
        """权重不是概率；lambda>1时有负权重，邻居换序不改聚合。"""
        mod = DifferentialNeighborPool(4, head_dim=2)
        with torch.no_grad():
            mod.lambda_q1.fill_(1); mod.lambda_k1.fill_(1)
            mod.lambda_q2.zero_(); mod.lambda_k2.zero_()
        x = torch.randn(2, 5, 4)
        self.assertTrue((mod.weights(x) < 0).any())
        torch.testing.assert_close(mod(x), mod(x[:, [4, 1, 3, 0, 2]]), rtol=1e-5, atol=1e-6)

    def test_diff_batch_isolation(self):
        """其他样本不参与单组Query构造或邻居权重。"""
        mod = DifferentialNeighborPool(8)
        x = torch.randn(3, 6, 8)
        torch.testing.assert_close(mod(x), torch.cat([mod(row[None]) for row in x]))

    def test_asb_author_mask_and_threshold_surrogate(self):
        """与作者掩码数值一致，核对声明过的阈值代理梯度。"""
        from FECNet import fftlayer
        ref = author_class('tslanet.py', 'Adaptive_Spectral_Block')(4)
        mod = AdaptiveSpectralFilter(fftlayer(nn.Parameter(torch.randn(5, 4, 2))))
        with torch.no_grad(): ref.threshold_param.copy_(mod.threshold_param)
        z = torch.randn(2, 5, 4, dtype=torch.complex64)
        torch.testing.assert_close(mod.mask(z), ref.create_adaptive_high_freq_mask(z))
        mod.mask(z).sum().backward()
        torch.testing.assert_close(mod.threshold_param.grad, torch.tensor([10.]))

    def test_asb_zero_extra_matches_original_and_is_finite(self):
        """零初始化额外谱权重时与原FFT逐位一致，零输入反传有限。"""
        from FECNet import fftlayer
        weight = nn.Parameter(torch.randn(5, 4, 2))
        original = fftlayer(weight)
        mod = AdaptiveSpectralFilter(original)
        x = torch.randn(2, 8, 4)
        torch.testing.assert_close(mod(x), original(x), rtol=0, atol=0)
        zero = torch.zeros_like(x, requires_grad=True)
        mod(zero).square().mean().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())

    def test_asb_full_formula_and_threshold_learning(self):
        """额外谱滤波、奇数长度和非零谱权重后的threshold梯度。"""
        from FECNet import fftlayer
        mod = AdaptiveSpectralFilter(fftlayer(nn.Parameter(torch.randn(4, 3, 2))))
        with torch.no_grad(): mod.complex_weight_high.fill_(.1)
        x = torch.randn(2, 7, 3)
        z = torch.fft.rfft(x, dim=1, norm='ortho')
        expected = torch.fft.irfft(z * (torch.view_as_complex(mod.complex_weight)
                    + mod.mask(z) * torch.view_as_complex(mod.complex_weight_high)),
                                  n=7, dim=1, norm='ortho')
        torch.testing.assert_close(mod(x), expected)
        mod(x).square().mean().backward()
        self.assertGreater(mod.threshold_param.grad.abs().item(), 0)


class IntegrationTests(unittest.TestCase):
    """真实SECNet小输入，组件位置、端到端梯度、状态与单路边界。"""

    def test_source_manifest(self):
        """所有运行源码、配置及参考文件都必须在固定清单中。"""
        self.assertTrue(source_identity())

    def test_off_and_shared_initialization_rng(self):
        """每项先构造同一完整基线，共享参数初值和主随机流不变。"""
        torch.manual_seed(42)
        base = make_model('baseline', tiny=True)
        state = torch.get_rng_state().clone()
        for variant in VARIANTS:
            torch.manual_seed(42)
            mod = make_model(variant, tiny=True)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertFalse(hasattr(mod, 'snn'))
            self.assertFalse(mod.use_hyperbolic_gate)
            self.assertFalse(mod.use_cross_space_attention)
            self.assertEqual(len(mod.fft_sptaial_list), len(base.fft_sptaial_list))
            self.assertEqual(len(mod.fft_temporal_list), len(base.fft_temporal_list))
            for name, value in mod.state_dict().items():
                if name in base.state_dict() and value.shape == base.state_dict()[name].shape:
                    torch.testing.assert_close(value, base.state_dict()[name], rtol=0, atol=0)

    def test_disabled_path_matches_frozen_original(self):
        """新增聚合分派关闭时，与未修改原FECNet前向逐位相同。"""
        import types
        src = (ROOT / 'reference/FECNet_original.py').read_text(encoding='utf-8')
        original = types.ModuleType('original_fecnet')
        exec(compile(src, 'FECNet_original.py', 'exec'), original.__dict__)
        torch.manual_seed(42)
        a = make_model('baseline', tiny=True).eval()
        torch.manual_seed(42)
        b = original.FECNet(num_classes=101, group_number=[96, 48, 24, 12]).eval()
        data = points(1)
        torch.manual_seed(13); ya = a(data)
        torch.manual_seed(13); yb = b(data)
        torch.testing.assert_close(ya, yb, rtol=0, atol=0)

    def test_exact_replacement_locations(self):
        """只改规定位置，Derf不替换分类器或全局BN，ASB不改组内FFT。"""
        a = make_model('derf', tiny=True)
        self.assertEqual(sum(isinstance(m, DynamicErf) for m in a.modules()), 3)
        self.assertIsInstance(a.bn_global_list[-1], nn.BatchNorm1d)
        self.assertIsInstance(a.classifier[2], nn.BatchNorm1d)
        b = make_model('diffpool', tiny=True)
        self.assertEqual(sum(isinstance(m, DifferentialNeighborPool) for m in b.modules()), 1)
        c = make_model('asb', tiny=True)
        self.assertEqual(sum(isinstance(m, AdaptiveSpectralFilter) for m in c.modules()), 1)

    def test_real_model_backward_and_five_optimizer_steps(self):
        """真实单路各五步，有限loss/梯度；新参数和旧骨干均参与学习。"""
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(42)
                model = make_model(variant, tiny=True)
                ids = {id(p) for p in model.parameters()}
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
                names = set()
                for _ in range(5):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(points())
                    loss = model_loss(model, logits, torch.tensor([1, 7])); loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                        if p.grad is not None))
                    names.update(n for n, p in model.named_parameters()
                                 if p.grad is not None and p.grad.abs().sum() > 0)
                    optimizer.step()
                self.assertEqual(ids, {id(p) for p in model.parameters()})
                self.assertTrue(any('embed_dim' in n for n in names))
                self.assertTrue(any('classifier' in n for n in names))
                marker = {'diffpool':'aggregation_list.2.q_proj',
                          'derf':'bn_local_list.2.alpha',
                          'asb':'fft_temporal_list.2.complex_weight_high'}[variant]
                self.assertTrue(any(marker in n for n in names), names)
                if variant == 'asb':
                    self.assertTrue(any('threshold_param' in n for n in names))

    def test_eval_tail_batch_strict_reload_and_no_carry(self):
        """尾batch及A→B→A，无跨调用状态；严格模型重载一致。"""
        for variant in VARIANTS:
            model = make_model(variant, tiny=True).eval()
            other = copy.deepcopy(model)
            other.load_state_dict(model.state_dict(), strict=True)
            data = points(1)
            torch.manual_seed(8); y = model(data)
            model(points(1))
            torch.manual_seed(8)
            torch.testing.assert_close(y, model(data), rtol=0, atol=0)
            torch.manual_seed(8)
            torch.testing.assert_close(y, other(data), rtol=0, atol=0)

    def test_optimizer_scheduler_rng_and_ema_resume(self):
        """训练一步后恢复模型/优化器/调度/RNG/EMA，下一步逐位接续。"""
        for variant in VARIANTS:
            torch.manual_seed(4)
            a = make_model(variant, tiny=True)
            opt = torch.optim.AdamW(a.parameters(), lr=.001, weight_decay=.0001)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
            ema = copy.deepcopy(a).eval()
            data, labels = points(), torch.tensor([1, 2])
            model_loss(a, a(data), labels).backward(); opt.step(); sch.step(); ema_update(ema, a)
            state = copy.deepcopy((a.state_dict(), opt.state_dict(), sch.state_dict(), rng_state(), ema.state_dict()))
            b = make_model(variant, tiny=True); b.load_state_dict(state[0], strict=True)
            optb = torch.optim.AdamW(b.parameters(), lr=.001, weight_decay=.0001)
            schb = torch.optim.lr_scheduler.CosineAnnealingLR(optb, 100)
            optb.load_state_dict(state[1]); schb.load_state_dict(state[2])
            emab = copy.deepcopy(b).eval(); emab.load_state_dict(state[4], strict=True)
            for model, optimizer, scheduler, avg in [(a, opt, sch, ema), (b, optb, schb, emab)]:
                restore_rng(copy.deepcopy(state[3])); optimizer.zero_grad(set_to_none=True)
                model_loss(model, model(data), labels).backward()
                optimizer.step(); scheduler.step(); ema_update(avg, model)
            self.assertEqual(sch.get_last_lr(), schb.get_last_lr())
            for left, right in [(a, b), (ema, emab)]:
                for name, value in left.state_dict().items():
                    torch.testing.assert_close(value, right.state_dict()[name], rtol=0, atol=0)

    def test_no_pretraining_load(self):
        """构造三项均不得加载checkpoint或外部权重。"""
        with patch('torch.load', side_effect=AssertionError('Unexpected load')):
            for variant in VARIANTS:
                make_model(variant, tiny=True)

    def test_diagnostics_do_not_advance_rng_or_change_state(self):
        """诊断只读取标量，不新增前向、不更新BN或消耗随机数。"""
        for variant in VARIANTS:
            model = make_model(variant, tiny=True).eval()
            model(points(1))
            state = copy.deepcopy(model.state_dict())
            rng = torch.get_rng_state().clone()
            report = component_diagnostics(model)
            self.assertTrue(report)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for name, value in state.items():
                torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
