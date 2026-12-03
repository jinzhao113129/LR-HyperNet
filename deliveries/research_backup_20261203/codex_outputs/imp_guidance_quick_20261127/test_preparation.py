"""三个独立准备包的CPU验收，不接GPU、不训练真实数据。"""
from __future__ import annotations

import copy
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run import (make_model, make_optimizer, model_loss, restore_rng, rng_state,
                 smoothed_ce, restore_training)
from run import select_gpu
from imp_branch import DualBranch, InitialPotentialLIF, IMPFeatures, event_frames
from muon_optimizer import MuonWithAdamW, parameter_groups

torch.set_num_threads(2)


class OptimizerTests(unittest.TestCase):
    """参数分组、AdamW一致性、卷积展平与优化器恢复。"""

    def test_aux_matches_torch(self):
        """辅助组五步更新与标准AdamW一致。"""
        a = nn.Parameter(torch.randn(4, dtype=torch.float64))
        b = nn.Parameter(a.detach().clone())
        ours = MuonWithAdamW([dict(params=[a], kind='adamw', lr=.001, weight_decay=.0001)])
        reference = torch.optim.AdamW([b], lr=.001, weight_decay=.0001)
        for _ in range(5):
            gradient = torch.randn_like(a)
            a.grad, b.grad = gradient.clone(), gradient.clone()
            ours.step()
            reference.step()
        torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)

    def test_none_gradient_unchanged(self):
        """无梯度参数完全不变，包括权重衰减与状态。"""
        param = nn.Parameter(torch.ones(4, 4))
        optimizer = MuonWithAdamW([dict(params=[param], kind='muon', lr=.02, weight_decay=.1)])
        optimizer.step()
        torch.testing.assert_close(param, torch.ones_like(param), rtol=0, atol=0)
        self.assertFalse(optimizer.state)

    def test_conv_flatten_and_restore(self):
        """1D卷积按out×in/k处理，恢复后更新与连续执行逐位一致。"""
        torch.manual_seed(3)
        a = nn.Parameter(torch.randn(4, 3, 1))
        group = lambda p: [dict(params=[p], kind='muon', lr=.02, weight_decay=.0001)]
        optimizer = MuonWithAdamW(group(a))
        a.grad = torch.randn_like(a)
        optimizer.step()
        b = nn.Parameter(a.detach().clone())
        resumed = MuonWithAdamW(group(b))
        resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        a.grad = torch.randn_like(a)
        b.grad = a.grad.clone()
        optimizer.step()
        resumed.step()
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_actual_network_partition(self):
        """覆盖所有参数且不重复；输入层、FFT和输出分类层不进Muon。"""
        model = make_model('muon', tiny=True)
        groups, report = parameter_groups(model, .001, .02, .0001)
        parameters = [p for g in groups for p in g['params']]
        self.assertEqual(len(parameters), len(set(map(id, parameters))))
        self.assertEqual(set(map(id, parameters)), {id(p) for p in model.parameters() if p.requires_grad})
        for row in report:
            if row['name'].startswith(('embedding.', 'embed.', 'fft_')) or row['name'].endswith('bias'):
                self.assertEqual(row['kind'], 'adamw', row)
        self.assertTrue(any(r['kind'] == 'muon' for r in report))
        linears = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
        final = next(r for r in report if r['name'] == linears[-1] + '.weight')
        self.assertEqual(final['kind'], 'adamw')

    def test_optimizer_does_not_change_architecture(self):
        """Muon基础网络参数结构与无组件SECNet一致，没有token模块。"""
        torch.manual_seed(42)
        model = make_model('muon', tiny=True)
        before = copy.deepcopy(model.state_dict())
        make_optimizer(model, 'muon')
        self.assertFalse(any('global_readout.' in k for k in before))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)


class SNNTests(unittest.TestCase):
    """事件数分段、膜电位状态、双分支梯度和严格加载。"""

    def test_frames_preserve_counts_order_polarity(self):
        """32事件分16段且正负分离，时间乱序不改变无并列时间的结果。"""
        data = torch.rand(2, 4, 32)
        data[:, 0] = torch.arange(32) / 32
        data[:, 3] = torch.where(torch.arange(32) % 2 == 0, -1., 1.)
        frames = event_frames(data, size=16)
        self.assertEqual(frames.shape, (16, 2, 2, 16, 16))
        self.assertEqual(frames.sum().item(), 64)
        self.assertTrue(torch.all(frames.sum(dim=(2, 3, 4)) == 2))
        order = torch.randperm(32)
        torch.testing.assert_close(frames, event_frames(data[:, :, order], size=16))
        with self.assertRaises(ValueError):
            event_frames(data * 2, size=16)

    def test_lif_known_recurrence_and_no_leakage(self):
        """手算tau2软重置序列，重复调用相同且初始膜电位有梯度。"""
        node = InitialPotentialLIF(1, 1)
        with torch.no_grad():
            node.initial.fill_(.5)
        x = torch.full((4, 2, 1, 1, 1), 2.)
        first = node(x)
        voltage, expected = .5, []
        for _ in range(4):
            voltage += (2 - voltage) / 2
            spike = float(voltage >= 1)
            voltage -= spike
            expected.append(spike)
        torch.testing.assert_close(first[:, 0, 0, 0, 0], torch.tensor(expected))
        torch.testing.assert_close(first, node(x), rtol=0, atol=0)
        first.sum().backward()
        self.assertGreater(node.initial.grad.abs().sum().item(), 0)

    def test_parameters_registered_before_first_forward(self):
        """初始膜电位在构建时已注册，优化器不会漏掉动态新增参数。"""
        model = IMPFeatures(16, (4, 8, 12, 16))
        before = {id(p) for p in model.parameters()}
        model(torch.rand(16, 2, 2, 16, 16))
        self.assertEqual(before, {id(p) for p in model.parameters()})
        self.assertEqual(sum('initial' in n for n, _ in model.named_parameters()), 8)

    def test_dual_gradient_restore_and_tail_batch(self):
        """两路均反传，严格重载一致，eval支持最后单条样本。"""
        class TinySEC(nn.Module):
            """独立支路接口测试替身，不替代10240点GPU验收。"""
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(4, 8, 1)
                self.classifier = nn.Identity()
            def forward(self, x):
                return self.classifier(self.conv(x).mean(-1))
        torch.manual_seed(7)
        model = DualBranch(TinySEC(), 8, size=16, widths=(4, 8, 12, 16))
        x = torch.rand(2, 4, 64)
        x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
        logits = model(x)
        loss = model_loss(model, logits, torch.tensor([1, 2]))
        loss.backward()
        for prefix in ('secnet.', 'snn.', 'fusion_head.'):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for n, p in model.named_parameters() if n.startswith(prefix)))
        model.eval()
        model.temporal_logits = None
        other = copy.deepcopy(model)
        other.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(model(x[:1]), other(x[:1]), rtol=0, atol=0)

    def test_real_secnet_dual_forward(self):
        """缩小点数的真实SECNet双路能端到端前反向，不替代GPU大输入冒烟。"""
        model = make_model('dual', tiny=True)
        x = torch.rand(2, 4, 128)
        x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
        result = model(x)
        self.assertEqual(result.shape, (2, 101))
        model_loss(model, result, torch.tensor([2, 5])).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.secnet.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.snn.parameters()))


class ProtocolTests(unittest.TestCase):
    """损失与随机状态口径检查。"""

    def test_smoothing_matches_legacy(self):
        """与旧快测eps=.2定义一致。"""
        logits = torch.randn(3, 101)
        labels = torch.tensor([0, 50, 100])
        target = torch.full_like(logits, .2 / 100)
        target.scatter_(1, labels[:, None], .8)
        expected = -(target * logits.log_softmax(-1)).sum(-1).mean()
        torch.testing.assert_close(smoothed_ce(logits, labels), expected, rtol=0, atol=0)

    def test_gpu_mapping_and_busy_refusal(self):
        """单卡物理编号映射逻辑0，卡忙或外部指定冲突都拒绝。"""
        inventory = '0, GPU-zero, RTX3090, 24576, 20, 0\n1, GPU-one, RTX3090, 24576, 20, 0'
        with patch.dict('os.environ', {}, clear=True):
            with patch('subprocess.check_output', side_effect=[inventory, '']):
                result = select_gpu(1)
            self.assertEqual(result['physical_index'], 1)
            self.assertEqual(result['logical_device'], 0)
            self.assertEqual(result['uuid'], 'GPU-one')
        with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '1'}, clear=True):
            with patch('subprocess.check_output', side_effect=[inventory, 'GPU-one, 123']):
                with self.assertRaises(RuntimeError):
                    select_gpu(1)
        with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '0'}, clear=True):
            with patch('subprocess.check_output', return_value=inventory):
                with self.assertRaises(RuntimeError):
                    select_gpu(1)

    def test_rng_roundtrip(self):
        """CPU随机序列及Python/NumPy序列往返可重放。"""
        state = rng_state()
        expected = (random.random(), np.random.rand(), torch.rand(4))
        restore_rng(state)
        actual = (random.random(), np.random.rand(), torch.rand(4))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)

    def test_full_training_restore_and_identity_guard(self):
        """模型/EMA/优化器/调度器/早停恢复，不同配置不能静默续训。"""
        model = nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
        model(torch.ones(2, 3)).sum().backward()
        optimizer.step()
        scheduler.step()
        ema = copy.deepcopy(model)
        identity = dict(batch=8, job='token')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pth'
            torch.save(dict(identity=identity, model=model.state_dict(), ema=ema.state_dict(),
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            epoch=3, best_acc=55., no_improve=2, rng=rng_state()), path)
            fresh = nn.Linear(3, 2)
            fresh_ema = copy.deepcopy(fresh)
            opt = torch.optim.AdamW(fresh.parameters(), lr=.001)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
            returned = restore_training(SimpleNamespace(resume=path), identity,
                                        fresh, opt, sched, fresh_ema)
            self.assertEqual(returned, (4, 55., 2))
            self.assertEqual(sched.get_last_lr(), scheduler.get_last_lr())
            for a, b in zip(model.parameters(), fresh.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                restore_training(SimpleNamespace(resume=path), dict(batch=4),
                                 fresh, opt, sched, fresh_ema)


if __name__ == '__main__':
    unittest.main(verbosity=2)
