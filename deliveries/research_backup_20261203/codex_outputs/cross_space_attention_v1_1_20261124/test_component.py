"""跨空间组件CPU验证，不调用服务器、不启动训练任务。"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch.nn import functional as F

from launch_common import BUNDLE, build_command

for folder in (BUNDLE, BUNDLE / 'models', BUNDLE / 'tools'):
    sys.path.insert(0, str(folder))
from models.FECNet import FECNet
from cross_space_attention import CrossSpaceAttention, pairwise_distance
from evaluate import restore

torch.set_num_threads(2)


def trainer_args(command: list) -> argparse.Namespace:
    """从真实训练器提取parser，不依赖本机安装训练日志工具。"""
    tree = ast.parse((BUNDLE / 'tools/train_frequency_ncaltech.py').read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_args')
    scope = {'argparse': argparse}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<parser>', 'exec'), scope)
    previous = sys.argv
    try:
        sys.argv = [command[1]] + command[2:]
        return scope['parse_args']()
    finally:
        sys.argv = previous


class ComponentTests(unittest.TestCase):
    """验证真实接线、梯度、旧路径兼容及严格恢复。"""

    def test_component_backward(self) -> None:
        """两种几何前向形状一致，超曲分支的曲率和Q/K/V均可训练。"""
        for geometry in ('hyperbolic', 'euclidean'):
            torch.manual_seed(7)
            block = CrossSpaceAttention(132, geometry=geometry, learnable=True)
            x = torch.randn(2, 132, 24, requires_grad=True)
            output = block(x)
            self.assertEqual(output.shape, x.shape)
            output.square().mean().backward()
            for name in ('input_projection.weight', 'graph_linear.weight',
                         'attention.in_proj_weight', 'output_projection.weight'):
                grad = block.get_parameter(name).grad
                self.assertTrue(torch.isfinite(grad).all(), name)
                self.assertGreater(grad.abs().sum().item(), 0, name)
            if geometry == 'hyperbolic':
                self.assertTrue(torch.isfinite(block.curvature_value.grad))
                self.assertGreater(block.curvature_value.grad.abs().item(), 0)

    def test_geometry_is_not_round_trip_identity(self) -> None:
        """只改曲率会改变结构查询，说明几何不只是exp/log空往返。"""
        torch.manual_seed(3)
        block = CrossSpaceAttention(64)
        inputs = torch.randn(2, 12, 64)
        a = block.structural_query(inputs)
        with torch.no_grad():
            block.curvature_value.add_(1.)
        b = block.structural_query(inputs)
        self.assertGreater((a - b).abs().max().item(), 1e-7)
        points = torch.randn(2, 8, 64) * .01
        distance = pairwise_distance(points, torch.tensor(.4))
        self.assertTrue(torch.isfinite(distance).all())
        torch.testing.assert_close(distance, distance.transpose(1, 2))

    def test_edge_cases(self) -> None:
        """零特征、单节点、邻居数超过节点及非法配置都有明确行为。"""
        for count in (1, 2, 16):
            block = CrossSpaceAttention(32, neighbors=32)
            x = torch.zeros(2, 32, count, requires_grad=True)
            result = block(x)
            result.square().sum().backward()
            self.assertTrue(torch.isfinite(result).all())
            self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaises(ValueError):
            CrossSpaceAttention(32, hidden_dim=63, heads=4)
        with self.assertRaises(ValueError):
            CrossSpaceAttention(32, geometry='unknown')

    def test_real_fecnet_single_component(self) -> None:
        """真实SECNet前向只调用最后一层组件一次，未启用门控或G16。"""
        torch.manual_seed(42)
        model = FECNet(101, group_number=[96, 48, 24, 12], use_cross_space_attention=True)
        calls = []
        hook = model.cross_space_block.register_forward_hook(lambda m, a, o: calls.append(tuple(a[0].shape)))
        result = model(torch.randn(2, 4, 128))
        F.cross_entropy(result, torch.tensor([1, 2])).backward()
        hook.remove()
        self.assertEqual(calls, [(2, 540, 24)])
        self.assertEqual(result.shape, (2, 101))
        self.assertFalse(model.use_hyperbolic_gate)
        self.assertFalse(hasattr(model, 'hyper_gates'))
        self.assertFalse(any('LocalRemote' in type(g).__name__ for g in model.local_grouper_list))
        self.assertGreater(model.cross_space_block.output_projection.weight.grad.abs().sum().item(), 0)

    def test_backbone_initialization_and_disabled_parity(self) -> None:
        """开关组件不改变骨干初始化；关闭时与旧源码逐元素一致。"""
        torch.manual_seed(42)
        base = FECNet(101, group_number=[96, 48, 24, 12])
        torch.manual_seed(42)
        enabled = FECNet(101, group_number=[96, 48, 24, 12], use_cross_space_attention=True)
        for key, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, enabled.state_dict()[key]), key)
        old_path = Path(__file__).resolve().parent / 'reference/FECNet_before_csa.py'
        spec = importlib.util.spec_from_file_location('old_fecnet_reference', old_path)
        old_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old_module)
        old = old_module.FECNet(101, group_number=[96, 48, 24, 12]).eval()
        old.load_state_dict(base.state_dict(), strict=True)
        base.eval()
        x = torch.randn(2, 4, 128)
        torch.manual_seed(123)
        a = base(x)
        torch.manual_seed(123)
        b = old(x)
        self.assertTrue(torch.equal(a, b))

    def test_parser_and_strict_restore(self) -> None:
        """参数透传至模型和推理恢复，不丢新权重；缺少新权重则拒绝。"""
        command = build_command('quick', 'hyperbolic', Path('/data'), 'csa', sys.executable)
        args = trainer_args(command)
        self.assertTrue(args.cross_space_attention)
        self.assertFalse(args.hyperbolic_gate or args.remote_g16)
        self.assertEqual((args.batch_size, args.grad_accum, args.num_point), (4, 8, 10240))
        self.assertEqual((args.csa_stage, args.csa_dim, args.csa_heads), (2, 64, 4))
        args.fps_groups, args.num_point = 96, 128
        model = FECNet(101, group_number=[96, 48, 24, 12], use_cross_space_attention=True).eval()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'model.pth'
            state = dict(net=model.state_dict(), args=vars(args))
            torch.save(state, path)
            rebuilt, saved = restore(path, 'raw')
            self.assertTrue(saved['cross_space_attention'])
            x = torch.rand(2, 4, 128)
            torch.manual_seed(42)
            a = model(x)
            torch.manual_seed(42)
            b = rebuilt(x)
            self.assertTrue(torch.equal(a, b))
            broken = copy.deepcopy(state)
            del broken['net']['cross_space_block.graph_linear.weight']
            torch.save(broken, path)
            with self.assertRaises(RuntimeError):
                restore(path, 'raw')
            torch.save(state, path)
            with self.assertRaises(ValueError):
                restore(path, 'ema')


if __name__ == '__main__':
    unittest.main(verbosity=2)
