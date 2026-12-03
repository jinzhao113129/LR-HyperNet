"""固定几何、公平对照、设备选择与诊断无副作用的CPU验收。"""
import copy
import ast
from pathlib import Path
import random
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from launch_common import BUNDLE, build_command
from gpu_runtime import choose_gpu
from test_component import trainer_args
from cross_space_attention import CrossSpaceAttention
from csa_diagnostics import diagnose, preserved_rng
from models.FECNet import FECNet
from compare_paired import compare


class V11Tests(unittest.TestCase):
    """新增接口和实验口径测试。"""

    def test_fixed_constants(self) -> None:
        """多步AdamW及weight decay都不能改动固定buffer。"""
        model = CrossSpaceAttention(32)
        names = ['curvature_value', 'temperature_value', 'residual_scale']
        before = {n: model.get_buffer(n).clone() for n in names}
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.5)
        for _ in range(3):
            optimizer.zero_grad()
            model(torch.randn(2, 32, 16)).square().mean().backward()
            optimizer.step()
        for name in names:
            self.assertTrue(torch.equal(before[name], model.get_buffer(name)))
            self.assertNotIn(name, dict(model.named_parameters()))
        self.assertAlmostEqual(model.curvature().item(), .4, places=6)

    def test_only_distance_changes(self) -> None:
        """强制两臂使用相同距离后输出相同，证明无隐藏几何分支。"""
        import cross_space_attention as module
        a = CrossSpaceAttention(32, geometry='euclidean')
        b = CrossSpaceAttention(32, geometry='hyperbolic')
        b.load_state_dict(a.state_dict(), strict=True)
        x = torch.randn(2, 32, 20)
        original = module.pairwise_distance
        with patch.object(module, 'pairwise_distance', side_effect=lambda p, c: original(p, None)):
            self.assertTrue(torch.equal(a(x), b(x)))
        self.assertGreater((a(x) - b(x)).abs().max().item(), 0)

    def test_diagnostics_preserve_state_rng_and_output(self) -> None:
        """诊断不更新原模型BN、不改变训练状态与各随机流。"""
        model = FECNet(101, group_number=[96, 48, 24, 12], use_cross_space_attention=True)
        x = torch.rand(2, 4, 128)
        state = copy.deepcopy(model.state_dict())
        random.seed(4)
        np.random.seed(4)
        torch.manual_seed(4)
        with preserved_rng():
            expected = (random.random(), np.random.rand(), torch.rand(3))
        result = diagnose(model, x)
        actual = (random.random(), np.random.rand(), torch.rand(3))
        self.assertEqual(expected[:2], actual[:2])
        self.assertTrue(torch.equal(expected[2], actual[2]))
        self.assertTrue(model.training)
        for k, value in state.items():
            self.assertTrue(torch.equal(value, model.state_dict()[k]), k)
        self.assertEqual(result['graph']['support'], 16)
        self.assertEqual(result['attention']['support'], 24)
        self.assertEqual(len(result['attention_per_head']), 4)

    def test_device_selection(self) -> None:
        """外部顺序与UUID均正确；全忙或显式禁用时拒绝。"""
        rows = [dict(index=i, uuid=f'GPU-{i}', name='3090', compute_busy=i == 0,
                     memory_used_mib=80, utilization=0) for i in range(3)]
        self.assertEqual(choose_gpu(rows, None)['index'], 1)
        self.assertEqual(choose_gpu(rows, '2,1')['logical_device'], 0)
        self.assertEqual(choose_gpu(rows, '0,2')['logical_device'], 1)
        self.assertEqual(choose_gpu(rows, 'GPU-1')['index'], 1)
        for mask in ('', '-1', '0'):
            with self.assertRaises(RuntimeError):
                choose_gpu(rows, mask)

    def test_pilot_parser(self) -> None:
        """三臂仅组件开关和几何不同，固定配方与常量默认一致。"""
        for variant in ('baseline', 'euclidean', 'hyperbolic'):
            args = trainer_args(build_command('pilot', variant, Path('/data'), 'pilot', sys.executable))
            self.assertEqual((args.epoch, args.patience, args.batch_size, args.grad_accum), (100, 15, 4, 8))
            self.assertFalse(args.csa_learnable)
            self.assertEqual((args.csa_curvature, args.csa_temperature, args.csa_residual), (.4, 1., .1))
            self.assertFalse(args.remote_g16 or args.hyperbolic_gate)

    def test_fixed_buffers_ema(self) -> None:
        """真实训练器EMA更新后固定常量仍逐元素相同。"""
        source = (BUNDLE / 'tools/train_frequency_ncaltech.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelEMA')
        scope = {'torch': torch}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<EMA>', 'exec'), scope)
        model = torch.nn.Module()
        model.cross_space_block = CrossSpaceAttention(32)
        ema = scope['ModelEMA'](model)
        for _ in range(100):
            ema.update(model)
        for name, value in model.named_buffers():
            self.assertTrue(torch.equal(value, ema.state_dict()[name]), name)

    def test_paired_endpoint(self) -> None:
        """已知六个改善零伤害时精确双侧p=0.03125，拒绝错配。"""
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary) / 'a.npz', Path(temporary) / 'b.npz'
            shared = dict(y_true=np.zeros(6, dtype=int), seed=42, batch=4,
                          weights='raw', data_sha256='same')
            np.savez(a, **shared, y_pred=np.ones(6, dtype=int))
            np.savez(b, **shared, y_pred=np.zeros(6, dtype=int))
            result = compare(a, b)
            self.assertEqual(result['gained'], 6)
            self.assertEqual(result['harmed'], 0)
            self.assertEqual(result['mcnemar_exact_two_sided_p'], .03125)
            shared['seed'] = 137
            np.savez(b, **shared, y_pred=np.zeros(6, dtype=int))
            with self.assertRaises(ValueError):
                compare(a, b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
