"""隔离快照上的真实网络组合、反传、checkpoint和两协议测试。"""
import argparse
import ast
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from launch_common import BUNDLE, build_command, verify_sources

torch.set_num_threads(1)
for directory in (BUNDLE, BUNDLE/'models', BUNDLE/'tools'):
    sys.path.insert(0, str(directory))
from models.FECNet import FECNet, HyperbolicGate
from local_remote_grouper_v2 import LocalRemoteGrouper
import extract_preds


def parse_command(command: list) -> argparse.Namespace:
    """只提取真实trainer的argparse函数，避免导入训练依赖或启动主循环。"""
    source = (BUNDLE/'tools/train_frequency_ncaltech.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_args')
    namespace = {'argparse': argparse}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<trainer-argparse>', 'exec'), namespace)
    old = sys.argv
    try:
        sys.argv = [command[1]]+command[2:]
        return namespace['parse_args']()
    finally:
        sys.argv = old


class FusionTests(unittest.TestCase):
    """测试真实生产快照的组合路径，不替换FPS、选点或门控计算。"""

    def test_profiles_and_flags(self) -> None:
        """小样本和全量保持不同数据/增强/早停协议，标志可被真实parser接受。"""
        verify_sources()
        quick = parse_command(build_command('quick', 'fusion', Path('/data'), 'quick', sys.executable))
        self.assertEqual((quick.batch_size, quick.grad_accum, quick.num_point), (4, 8, 10240))
        self.assertEqual((quick.epoch, quick.patience, quick.augment, quick.ema), (300, 20, 3, .999))
        self.assertTrue(quick.hyperbolic_gate and quick.remote_g16)
        self.assertEqual(quick.g16_treatment, 'cosine_near')
        full = parse_command(build_command('full', 'hgate', Path('/full'), 'full', sys.executable))
        self.assertEqual((full.batch_size, full.grad_accum, full.epoch), (16, 2, 150))
        self.assertEqual((full.augment, full.patience, full.ema), (0, 0, 0.))
        self.assertTrue(full.hyperbolic_gate)
        self.assertFalse(full.remote_g16)
        with self.assertRaises(ValueError):
            build_command('quick', 'fusion', Path('/data'), '../old', sys.executable)

    def test_forward_backward_both_components(self) -> None:
        """三stage确实经过cosine选择和双曲门控，且双方均有有限非零梯度。"""
        torch.manual_seed(42)
        model = FECNet(101, group_number=[96, 48, 24, 12],
                       use_remote_g16=True, g16_treatment='cosine_near',
                       use_hyperbolic_gate=True)
        calls = {'gates': 0, 'selectors': 0}
        handles = []
        for module in model.modules():
            if isinstance(module, HyperbolicGate):
                handles.append(module.register_forward_hook(lambda *a: calls.update(gates=calls['gates']+1)))
        for grouper in model.local_grouper_list:
            self.assertIsInstance(grouper, LocalRemoteGrouper)
            handles.append(grouper.remote_selector.register_forward_hook(self.selector_hook(calls)))
        x = torch.rand(2, 4, 128)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 101))
        self.assertTrue(torch.isfinite(logits).all())
        F.cross_entropy(logits, torch.tensor([3, 7])).backward()
        for gate in model.hyper_gates:
            gradient = gate.in_proj.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.)
        grads = [p.grad for n, p in model.named_parameters() if 'hyper_agg' in n and p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.)
        self.assertEqual(calls, {'gates': 3, 'selectors': 3})
        for handle in handles:
            handle.remove()

    def selector_hook(self, calls: dict):
        """校验每stage16点无重复、不含局部24点且按余弦相似选择。"""
        def hook(module, args, indices):
            """检查实际selector输出，不仅检查flag是否存在。"""
            center, points, local = args[:3]
            self.assertTrue(module.use_cosine)
            self.assertEqual(indices.shape[-1], 16)
            self.assertTrue((indices.sort(-1).values.diff(dim=-1) != 0).all())
            self.assertFalse((indices.unsqueeze(-1) == local.unsqueeze(-2)).any())
            score = torch.bmm(F.normalize(center, dim=-1), F.normalize(points, dim=-1).transpose(1, 2))
            score.scatter_(-1, local, -torch.inf)
            expected = score.topk(16, -1).values.sort(-1).values
            actual = score.gather(-1, indices).sort(-1).values
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            calls['selectors'] += 1
        return hook

    def test_strict_checkpoint_rebuild(self) -> None:
        """真实推理build_model恢复两组件，严格加载不丢门控或G16参数。"""
        args = vars(parse_command(build_command('quick', 'fusion', Path('/data'), 'roundtrip', sys.executable)))
        args.update(fps_groups=96, num_point=128)
        model, _ = extract_preds.build_model(copy.deepcopy(args), 101)
        rebuilt, flags = extract_preds.build_model(copy.deepcopy(args), 101)
        result = rebuilt.load_state_dict(model.state_dict(), strict=True)
        self.assertFalse(result.missing_keys or result.unexpected_keys)
        self.assertTrue(flags['hyperbolic_gate'] and flags['remote_g16'])
        self.assertEqual(rebuilt.local_grouper_list[0].remote_selector.g16_treatment, 'cosine_near')
        self.assertEqual(len(rebuilt.hyper_gates), 3)
        model.eval()
        rebuilt.eval()
        x = torch.rand(2, 4, 128)
        with torch.no_grad():
            torch.manual_seed(42)
            a = model(x)
            torch.manual_seed(42)
            b = rebuilt(x)
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_stage2_preserves_components(self) -> None:
        """Stage-2严格恢复raw两模块并冻结，不允许丢弃门控参数。"""
        from stage2_backbone import load_backbone
        args = vars(parse_command(build_command('quick', 'fusion', Path('/data'), 's2', sys.executable)))
        args.update(fps_groups=96, num_point=128)
        model, _ = extract_preds.build_model(copy.deepcopy(args), 101)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'fixture.pth'
            torch.save(dict(net=model.state_dict(), args=args), path)
            restored = load_backbone(str(path), 101)
            self.assertTrue(restored.use_hyperbolic_gate)
            self.assertTrue(all(not p.requires_grad for p in restored.parameters()))
            self.assertEqual(restored.local_grouper_list[0].remote_selector.g16_treatment, 'cosine_near')
            corrupt = dict(model.state_dict())
            corrupt.pop('hyper_gates.0.in_proj.weight')
            torch.save(dict(net=corrupt, args=args), path)
            with self.assertRaises(RuntimeError):
                load_backbone(str(path), 101)

    def test_full_data_preflight(self) -> None:
        """稀疏H5验证62703/5226及九条/三条mark结构，不创建真实事件数据。"""
        import h5py
        from launch_common import inspect_h5
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for split, records, repeats in [('train', 6967, 9), ('test', 1742, 3)]:
                count = records*repeats
                with h5py.File(folder/(split+'.h5'), 'w') as file:
                    file.create_dataset('data', (count, 10240, 4), dtype='f4')
                    file.create_dataset('label', data=np.repeat(np.arange(records) % 101, repeats))
                    file.create_dataset('mark', data=np.repeat(np.arange(records), repeats))
            result = inspect_h5(folder, 'full')
            self.assertEqual(result['train']['shape'][0], 62703)
            self.assertEqual(result['test']['windows_per_mark'], [3])
            with self.assertRaises(ValueError):
                inspect_h5(folder, 'quick')

    def test_stage2_commands_and_completion(self) -> None:
        """三阶段命令匹配原parser，未满150轮的骨干不能提前接Stage-2。"""
        from run_stage2 import commands, validate_completed_stage1
        chain = commands(Path('/last.pth'), Path('/full'), Path('/out'), sys.executable, 16)
        names = ('stage2_extract_features.py', 'stage2_train.py', 'stage2_eval.py')
        for command, name in zip(chain, names):
            tree = ast.parse((BUNDLE/'stage2'/name).read_text(encoding='utf-8'))
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_args')
            context = dict(argparse=argparse, os=os, BASE_DIR='/stage2', ROOT_DIR='/bundle',
                           OFFICIAL_CKPT='/official.pth')
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<stage2-parser>', 'exec'), context)
            old = sys.argv
            try:
                sys.argv = [command[1]]+command[2:]
                parsed = context['parse_args']()
            finally:
                sys.argv = old
            if name == 'stage2_train.py':
                self.assertEqual((parsed.val_ratio, parsed.init, parsed.num_windows), (.1, 'scratch', 3))
            if name == 'stage2_eval.py':
                self.assertEqual(parsed.which, 'last')
        full = vars(parse_command(build_command('full', 'hgate', Path('/full'), 'full', sys.executable)))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'last_checkpoint.pth'
            torch.save(dict(args=full, epoch=149), path)
            self.assertTrue(validate_completed_stage1(path)['hyperbolic_gate'])
            torch.save(dict(args=full, epoch=148), path)
            with self.assertRaises(ValueError):
                validate_completed_stage1(path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
