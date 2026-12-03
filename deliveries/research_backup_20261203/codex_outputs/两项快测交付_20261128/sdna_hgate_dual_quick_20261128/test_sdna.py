"""SDNA来源一致性、时序状态、真实门控双路反传与恢复的CPU验收。"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from imp_branch import event_frames
from run import make_model, model_loss, rng_state, restore_rng, ema_update
from sdna_branch import build_sdna_features
from sdna_vendor.compat import MultiStepLIFNode
from sdna_vendor.ilif import MultiStepMultiSpikeNode, _MultiSpikeFn
from sdna_vendor.model_sdna import Spiking_Elwise_NAT_Attention

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)


def points(batch=2, count=128):
    """生成合法归一化事件；无需读取真实数据或连接GPU。"""
    data = torch.rand(batch, 4, count)
    data[:, 3] = (data[:, 3] > .5).float() * 2 - 1
    return data


class SDNATests(unittest.TestCase):
    """验证保留作者结构与算子，而不是另写一个近似的SDNA。"""

    def test_vendor_operators_match_author_ast(self):
        """所有类与函数AST一致，差异只允许出现在顶部依赖导入。"""
        def definitions(path):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            return [ast.dump(node) for node in tree.body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
        self.assertEqual(definitions(ROOT / 'reference/sdna/model_sdna.py'),
                         definitions(ROOT / 'sdna_vendor/model_sdna.py'))
        self.assertEqual((ROOT / 'reference/sdna/ilif.py').read_bytes(),
                         (ROOT / 'sdna_vendor/ilif.py').read_bytes())

    def test_integer_spike_and_surrogate(self):
        """整数脉冲和STE开区间梯度符合作者定义，边界梯度为零。"""
        x = torch.tensor([-1., 0., .6, 1.6, 4., 5.], requires_grad=True)
        y = _MultiSpikeFn.apply(x, 4)
        torch.testing.assert_close(y, torch.tensor([0., 0., 1., 2., 4., 4.]))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([0., 0., 1., 1., 0., 0.]))

    def test_ilif_recurrence_reset_no_batch_leakage(self):
        """独立手算leaky积分、整数soft reset；重复调用无跨样本状态。"""
        node = MultiStepMultiSpikeNode(D=4, membrane=True, tau=1.5)
        x = torch.tensor([.9, 2.1, .3, 1.2]).reshape(4, 1, 1)
        mem, expected = 0., []
        for value in x.flatten().tolist():
            mem += (value - mem) / 1.5
            spike = float(torch.floor(torch.tensor(mem).clamp(0, 4) + .5))
            mem -= spike
            expected.append(spike / 4)
        torch.testing.assert_close(node(x).flatten(), torch.tensor(expected))
        node(x * 5)
        torch.testing.assert_close(node(x).flatten(), torch.tensor(expected), rtol=0, atol=0)

    def test_local_neighborhood_dilation_padding(self):
        """显式遍历核对3×3膨胀邻域和边界零填充，不拿全局均值冒充。"""
        attention = Spiking_Elwise_NAT_Attention(4, dilation=2, op_mode='local_sdsa')
        x = torch.randn(3, 2, 4, 5, 6)
        actual = attention._gather(x).mean(3).reshape_as(x)
        expected = torch.zeros_like(x)
        for y in range(5):
            for xx in range(6):
                for dy in (-2, 0, 2):
                    for dx in (-2, 0, 2):
                        if 0 <= y + dy < 5 and 0 <= xx + dx < 6:
                            expected[..., y, xx] += x[..., y + dy, xx + dx] / 9
        torch.testing.assert_close(actual, expected)

    def test_all_nodes_are_official_ilif(self):
        """构建即完成LIF替换；保留CPE、局部门控BN和逐通道Linear SDNA。"""
        model = build_sdna_features()
        self.assertFalse(any(isinstance(m, MultiStepLIFNode) for m in model.modules()))
        nodes = [m for m in model.modules() if isinstance(m, MultiStepMultiSpikeNode)]
        self.assertTrue(nodes)
        self.assertTrue(all(m.membrane and m.leaky and m.tau == 1.5 and m.D == 4 for m in nodes))
        blocks = [*model.stage1, *model.stage2]
        self.assertEqual(len(blocks), 3)
        self.assertTrue(all(m.use_cpe and m.ssa.op_mode == 'local_sdsa'
                            and m.ssa.gate_bn is not None and m.ssa.head_dim == 1 for m in blocks))
        self.assertEqual(model.dilations, (3, 2))
        self.assertIsInstance(model.head, nn.Identity)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1923584)

    def test_placeholder_never_silent_fallback(self):
        """错误配置不能静默改成另一种LIF神经元。"""
        with self.assertRaises(RuntimeError):
            MultiStepLIFNode()(torch.ones(2, 1))

    def test_no_external_weight_loading(self):
        """构造完整网络不调用torch.load或下载接口。"""
        with patch('torch.load', side_effect=AssertionError('Unexpected checkpoint load')):
            with patch('torch.hub.load_state_dict_from_url', side_effect=AssertionError('Download')):
                model = make_model('sdna_hgate_dual', tiny=True)
        self.assertTrue(model.secnet.use_hyperbolic_gate)
        self.assertFalse(any('Remote' in type(m).__name__ for m in model.secnet.modules()))

    def test_full_sdna_real_grid_and_time(self):
        """真实128网格、16步完整SDNA骨干CPU前向，非完整双路GPU验收。"""
        model = build_sdna_features().eval()
        with torch.inference_mode():
            x = event_frames(points(1, 10240))
            y = model.forward_features(x)
        self.assertEqual(y.shape, (16, 1, 256))
        self.assertTrue(torch.isfinite(y).all())

    def test_event_framing_same_as_previous_dual(self):
        """两路共享事件；每个事件只入一个网格且正负极性保持分离。"""
        data = points(2, 128)
        data[:, 0] = torch.arange(128) / 128
        frames = event_frames(data, size=16)
        self.assertEqual(frames.shape, (16, 2, 2, 16, 16))
        self.assertEqual(frames.sum().item(), 256)
        torch.testing.assert_close(frames.sum((0, 3, 4)),
                                   torch.stack([(data[:, 3] < 0).sum(1),
                                                (data[:, 3] > 0).sum(1)], 1).float())

    def test_real_secnet_hgate_dual_backward(self):
        """缩小采样数的真实SECNet＋门控＋SDNA全部端到端反传。"""
        torch.manual_seed(42)
        model = make_model('sdna_hgate_dual', tiny=True)
        before = {id(p) for p in model.parameters()}
        calls = []
        handles = [m.register_forward_hook(lambda *args: calls.append(1))
                   for m in model.secnet.hyper_gates]
        logits = model(points())
        model_loss(model, logits, torch.tensor([1, 5])).backward()
        for handle in handles:
            handle.remove()
        self.assertEqual(logits.shape, (2, 101))
        self.assertEqual(model.temporal_logits.shape, (16, 2, 101))
        self.assertEqual(len(calls), len(model.secnet.hyper_gates))
        for prefix in ['secnet.', 'snn.', 'sec_project.', 'snn_project.', 'fusion_head.']:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for n, p in model.named_parameters() if n.startswith(prefix)), prefix)
        for index in range(len(model.secnet.hyper_gates)):
            gate = model.secnet.hyper_gates[index]
            self.assertGreater(gate.in_proj.weight.grad.abs().sum(), 0)
            self.assertTrue(torch.isfinite(gate.curvature.grad).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                            if p.grad is not None))
        self.assertEqual(before, {id(p) for p in model.parameters()})

    def test_strict_reload_tail_batch_no_temporal_carry(self):
        """eval支持最后单条样本；打断调用与严格重载均不残留膜电位。"""
        model = make_model('sdna_hgate_dual', tiny=True).eval()
        other = make_model('sdna_hgate_dual', tiny=True).eval()
        other.load_state_dict(model.state_dict(), strict=True)
        data = points(1)
        torch.manual_seed(99)
        first = model(data)
        model(points(1))
        torch.manual_seed(99)
        torch.testing.assert_close(first, model(data), rtol=0, atol=0)
        torch.manual_seed(99)
        torch.testing.assert_close(first, other(data), rtol=0, atol=0)

    def test_exact_optimizer_ema_rng_resume(self):
        """真实双路连续训练与模型/优化器/EMA/RNG恢复后下一步逐位一致。"""
        torch.manual_seed(8)
        model = make_model('sdna_hgate_dual', tiny=True).train()
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        data, labels = points(), torch.tensor([2, 7])
        model_loss(model, model(data), labels).backward()
        opt.step()
        ema_update(ema, model)
        weights, optimizer, averaged = (copy.deepcopy(m) for m in
                                       (model.state_dict(), opt.state_dict(), ema.state_dict()))
        state = rng_state()
        opt.zero_grad(set_to_none=True)
        model_loss(model, model(data), labels).backward()
        opt.step()
        ema_update(ema, model)
        resumed = make_model('sdna_hgate_dual', tiny=True).train()
        resumed_ema = copy.deepcopy(resumed).eval()
        resumed.load_state_dict(weights, strict=True)
        resumed_ema.load_state_dict(averaged, strict=True)
        resumed_opt = torch.optim.AdamW(resumed.parameters(), lr=.001, weight_decay=.0001)
        resumed_opt.load_state_dict(optimizer)
        restore_rng(state)
        model_loss(resumed, resumed(data), labels).backward()
        resumed_opt.step()
        ema_update(resumed_ema, resumed)
        for left, right in [(model, resumed), (ema, resumed_ema)]:
            for key, value in left.state_dict().items():
                torch.testing.assert_close(value, right.state_dict()[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
