"""CPU验收：真实FIFO、因果性、增强、数据门槛、模型接线及恢复。"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
import zipfile

import h5py
import numpy as np
import torch

from augmentation import augmented_sample, transform
from history import HIGH, LOW, encode_history, normalize_points, sample_with_history
from legacy_exact_provenance import matched_record, require_unique_match, validate_manifest, write_split
from raw_io import decode_bin, sha256
from run_quick import BUNDLE, command
from tore_data import HistoryDataset, check_cache
from tore_state import capture_rng, restore_rng, updated_patience
from models.FECNet import FECNet

torch.set_num_threads(2)


def events(count: int = 8) -> np.ndarray:
    """生成同像素、微秒间隔、交替极性的真实小序列。"""
    return np.column_stack([np.arange(count) * 1000, np.ones(count),
                            np.ones(count), np.arange(count) % 2]).astype(float)


def write_cache(root: Path) -> None:
    """生成两条小记录的完整测试缓存，不用真实分类数据。"""
    report = dict(schema='tore_matched_cache_v1', query_policy='transformed_10ms_interval_lower_bound_v1',
                  ready=True, k=3, augment=3, splits={},
                  augmentation='legacy_exact_3versions_v1',
                  legacy_recipe_sha256='0' * 64, crop_trace_sha256='0' * 64)
    for split in ('train', 'test'):
        path = root / (split + '.h5')
        with h5py.File(path, 'w') as source:
            source['data'] = np.zeros((2, 8, 16), dtype=np.float32)
            source['label'] = [0, 1]
            source['mark'] = [1, 2]
            source.attrs['completed'] = True
        report['splits'][split] = dict(sha256=sha256(path))
    (root / 'cache_manifest.json').write_text(json.dumps(report), encoding='utf-8')


class HistoryTests(unittest.TestCase):
    """固定年龄编码、FIFO与增强语义。"""

    def test_first_event_has_no_history(self) -> None:
        """首个事件没有自身历史，缺失年龄与mask分开表示。"""
        result = encode_history(events())
        np.testing.assert_array_equal(result[0, :6], np.ones(6))
        np.testing.assert_array_equal(result[0, 6:], np.zeros(6))

    def test_two_polarities(self) -> None:
        """第二条只看到第一条负极性历史，第三条同时看到两极性。"""
        result = encode_history(events())
        np.testing.assert_array_equal(result[1, 6:], [1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(result[2, 6:], [1, 0, 0, 1, 0, 0])

    def test_latest_three_fifo(self) -> None:
        """超出容量后只保存最新3次，rank0是最新而不是最早。"""
        source = events(6)
        source[:, 3] = 0
        result = encode_history(source)
        expected = (np.log1p([1000, 2000, 3000]) - LOW) / (HIGH - LOW)
        np.testing.assert_allclose(result[5, :3], expected, atol=1e-7)

    def test_pixel_isolation(self) -> None:
        """其他像素的历史不会混入当前事件。"""
        source = events(2)
        source[1, 1] = 2
        np.testing.assert_array_equal(encode_history(source)[1, 6:], np.zeros(6))

    def test_future_does_not_change_past(self) -> None:
        """加入未来事件后，前缀编码逐元素保持不变。"""
        np.testing.assert_array_equal(encode_history(events(4)), encode_history(events(8))[:4])

    def test_tied_timestamp_stable_order(self) -> None:
        """同时间戳先查询后插入，只看到原始顺序中已发生的事件。"""
        source = events(3)
        source[:, 0] = 1000
        result = encode_history(source)
        self.assertEqual(result[0, 6:].sum(), 0)
        self.assertEqual(result[1, 6:].sum(), 1)
        self.assertEqual(result[2, 6:].sum(), 2)

    def test_each_record_resets_fifo(self) -> None:
        """多次调用编码器不共享队列。"""
        encode_history(events())
        self.assertEqual(encode_history(events())[0, 6:].sum(), 0)

    def test_duplicate_sampling_does_not_create_events(self) -> None:
        """重复补点只复制同一个查询结果。"""
        source = events()
        ids = np.array([0, 0, 3, 3])
        points = normalize_points(source[ids], 0, 7000)
        result = sample_with_history(source, ids, points)
        np.testing.assert_array_equal(result[0], result[1])
        np.testing.assert_array_equal(result[2], result[3])

    def test_time_clipping_and_mask(self) -> None:
        """超过5秒被截断，但有效旧历史不等于空历史。"""
        source = events(2)
        source[1, 0] = 10_000_000
        result = encode_history(source)
        self.assertEqual(result[1, 0], 1)
        self.assertEqual(result[1, 6], 1)
        self.assertEqual(result[0, 6], 0)

    def test_invalid_events_and_indices(self) -> None:
        """非法极性、像素、NaN和越界索引明确失败。"""
        for column, value in [(3, -1), (0, float('nan')), (1, .5)]:
            source = events()
            source[0, column] = value
            with self.assertRaises(ValueError):
                encode_history(source)
        with self.assertRaises(ValueError):
            sample_with_history(events(), np.array([999]), np.zeros((1, 4)))

    def test_decode_overflow(self) -> None:
        """正确移除溢出标记并累加8192微秒。"""
        payload = bytes([0, 0, 0, 31, 255, 0, 240, 0, 0, 0, 1, 1, 128, 0, 3])
        result = decode_bin(payload)
        np.testing.assert_array_equal(result[:, 0], [8191, 8195])
        np.testing.assert_array_equal(result[:, 3], [0, 1])

    def test_each_augmentation_rebuilds_history(self) -> None:
        """五种变换后仍满足因果前缀；不沿用原历史数组。"""
        for operation in ('crop', 'reverse', 'flip', 'jitter', 'dropout'):
            raw = transform(events(30), operation, np.random.default_rng(42))
            result = encode_history(raw)
            np.testing.assert_array_equal(result[:4], encode_history(raw[:4]))
            self.assertTrue(np.isfinite(result).all())
        flipped = transform(events(8), 'flip', np.random.default_rng(42))
        np.testing.assert_array_equal(encode_history(flipped)[1, 6:], [0, 0, 0, 1, 0, 0])

    def test_augmentation_reproducibility(self) -> None:
        """相同记录与版本种子产生相同样本及历史。"""
        left, a = augmented_sample(events(30), np.random.SeedSequence([42, 1, 2]), 64)
        right, b = augmented_sample(events(30), np.random.SeedSequence([42, 1, 2]), 64)
        np.testing.assert_array_equal(left, right)
        self.assertEqual(a, b)
        self.assertEqual(left.shape, (64, 16))


class DataTests(unittest.TestCase):
    """验证来源门槛、缓存与训练配置。"""

    def test_guessed_indices_rejected(self) -> None:
        """缺采样来源的清单在访问文件前即被拒绝。"""
        with self.assertRaisesRegex(ValueError, '原始索引'):
            matched_record({}, None, None, Path('.'))

    def test_unique_recovery_and_quantization_ambiguity(self) -> None:
        """唯一可验证的事后恢复可用，量化一对多不能退化为首匹配。"""
        raw = events(8)
        require_unique_match(raw, np.arange(8), 0, 7000, 0)
        raw = np.array([[1000, 1, 1, 0], [1100, 1, 1, 0]], dtype=float)
        with self.assertRaisesRegex(ValueError, '一对多'):
            require_unique_match(raw, np.array([0]), 1000, 1000, 1000)

    def test_cross_split_leak_and_duplicate_rows(self) -> None:
        """跨集合相同原始成员、相同内容或重复行都不能通过。"""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_cache(root)
            with h5py.File(root / 'train.h5') as train, h5py.File(root / 'test.h5') as test:
                rows = [dict(split=split, row=i, label=i, mark=i + 1,
                    raw_member=f'{split}/{i}.bin', raw_sha256=f'{split}{i}')
                    for split in ('train', 'test') for i in range(2)]
                manifest = dict(schema='tore_exact_provenance_v1', records=rows,
                    source_sha256={s: sha256(root / (s + '.h5')) for s in ('train', 'test')})
                validate_manifest(manifest, dict(train=train, test=test), strict=False)
                rows[2]['raw_member'] = rows[0]['raw_member']
                with self.assertRaisesRegex(ValueError, '泄漏'):
                    validate_manifest(manifest, dict(train=train, test=test), strict=False)
                rows[2]['raw_member'] = 'different_name.bin'
                rows[2]['raw_sha256'] = rows[0]['raw_sha256']
                with self.assertRaisesRegex(ValueError, '泄漏'):
                    validate_manifest(manifest, dict(train=train, test=test), strict=False)
                rows.append(dict(rows[0]))
                with self.assertRaisesRegex(ValueError, '重复行'):
                    validate_manifest(manifest, dict(train=train, test=test), strict=False)

    def test_streamed_export_synthetic_raw(self) -> None:
        """真实bin解析到增强H5链路可运行；原4通道与来源逐点一致。"""
        import hashlib
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            raw = events(8).astype(np.int64)
            encoded = np.column_stack([raw[:, 1], raw[:, 2],
                (raw[:, 3] << 7) | ((raw[:, 0] >> 16) & 127),
                (raw[:, 0] >> 8) & 255, raw[:, 0] & 255]).astype(np.uint8).tobytes()
            with zipfile.ZipFile(root / 'raw.zip', 'w') as target:
                target.writestr('test.bin', encoded)
            np.save(root / 'ids.npy', np.arange(8))
            points = normalize_points(raw, 0, 7000)
            with h5py.File(root / 'source.h5', 'w') as source:
                source['data'] = points[None]
                source['label'], source['mark'] = [1], [3]
            row = dict(row=0, label=1, mark=3, raw_member='test.bin',
                raw_sha256=hashlib.sha256(encoded).hexdigest(), window_start_index=0,
                window_stop_index=8, event_ids_file='ids.npy', event_ids_sha256=sha256(root / 'ids.npy'),
                time_origin_us=0, time_scale_us=7000, time_quantum_us=0,
                index_provenance='recorded_at_sampling')
            with h5py.File(root / 'source.h5') as source, zipfile.ZipFile(root / 'raw.zip') as archive:
                result = write_split(root / 'export.h5', 'train', [row], source, archive, root)
            self.assertEqual(result['rows'], 4)
            with h5py.File(root / 'export.h5') as exported:
                np.testing.assert_array_equal(exported['data'][0, :, :4], points)
                self.assertEqual(exported['data'].shape, (4, 8, 16))
                np.testing.assert_array_equal(exported['version'][:], [0, 1, 2, 3])

    def test_cache_gate_and_control_points(self) -> None:
        """小缓存测试control只去掉历史，默认真实数量门槛仍生效。"""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_cache(root)
            check_cache(root, strict=False)
            with self.assertRaises(ValueError):
                check_cache(root)
            history = HistoryDataset(root / 'train.h5', 'history')[0][0]
            control = HistoryDataset(root / 'train.h5', 'control')[0][0]
            torch.testing.assert_close(history[:, :4], control, rtol=0, atol=0)

    def test_tampered_cache_rejected(self) -> None:
        """缓存内容改变后摘要校验失败。"""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_cache(root)
            with h5py.File(root / 'test.h5', 'a') as target:
                target['data'][0, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, 'SHA'):
                check_cache(root, strict=False)

    def test_command_and_parser(self) -> None:
        """真实训练参数固定，不混入其他组件，增强调用不重复。"""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_cache(root)
            cmd = command(root, 'history', 8)
            tree = ast.parse((BUNDLE / 'tools/train_frequency_ncaltech.py').read_text('utf-8'))
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_args')
            import argparse
            scope = dict(argparse=argparse)
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<parser>', 'exec'), scope)
            before = sys.argv
            try:
                sys.argv = cmd[1:]
                args = scope['parse_args']()
            finally:
                sys.argv = before
            self.assertEqual((args.batch_size, args.grad_accum, args.epoch), (8, 4, 100))
            self.assertEqual((args.augment, args.ema, args.seed), (3, .999, 42))
            self.assertFalse(args.cross_space_attention or args.remote_g16 or args.hyperbolic_gate)

    def test_missing_data_never_selects_gpu(self) -> None:
        """缓存缺失时不能进入占卡阶段，也不创建训练输出。"""
        from unittest.mock import patch
        from run_quick import main
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            argv = ['run_quick.py', '--cache', str(root / 'missing'),
                    '--output', str(root / 'output'), '--execute']
            with patch.object(sys, 'argv', argv), patch('gpu_runtime.configure_gpu') as gpu:
                with self.assertRaises(FileNotFoundError):
                    main()
                gpu.assert_not_called()
            self.assertFalse((root / 'output').exists())


class ModelTests(unittest.TestCase):
    """真实SECNet模型接线，不用假骨干替代测试。"""

    def model(self, enabled: bool) -> FECNet:
        """缩减中心数量以便CPU测试，保持实际特征通道。"""
        return FECNet(101, group_number=[96, 48, 24, 12], use_tore_history=enabled)

    def test_backward_real_model(self) -> None:
        """16通道输入前4维仍走原几何路径，历史投影获得梯度。"""
        model = self.model(True)
        x = torch.randn(2, 16, 128)
        x[:, 10:] = 1
        output = model(x)
        torch.nn.functional.cross_entropy(output, torch.tensor([1, 2])).backward()
        self.assertEqual(output.shape, (2, 101))
        grads = [p.grad for p in model.tore_projection.parameters()]
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads))
        self.assertFalse(model.use_hyperbolic_gate)

    def test_shared_initialization(self) -> None:
        """历史投影初始化不消耗骨干随机流。"""
        torch.manual_seed(42)
        base = self.model(False)
        torch.manual_seed(42)
        history = self.model(True)
        for key, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, history.state_dict()[key]), key)

    def test_disabled_reference_equivalence(self) -> None:
        """关闭组件与冻结CSA包的无组件路径逐元素相同。"""
        reference = Path(__file__).parent / 'reference/FECNet_before_history.py'
        spec = importlib.util.spec_from_file_location('reference_fecnet', reference)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old = module.FECNet(101, group_number=[96, 48, 24, 12]).eval()
        new = self.model(False).eval()
        new.load_state_dict(old.state_dict(), strict=True)
        points = torch.randn(2, 4, 128)
        with torch.no_grad():
            torch.manual_seed(99)
            a = old(points)
            torch.manual_seed(99)
            b = new(points)
        self.assertTrue(torch.equal(a, b))

    def test_strict_state_and_invalid_input(self) -> None:
        """新增权重不能静默丢失；16/4通道输入不能混用。"""
        enabled = self.model(True)
        other = self.model(True)
        other.load_state_dict(enabled.state_dict(), strict=True)
        with self.assertRaises(RuntimeError):
            self.model(False).load_state_dict(enabled.state_dict(), strict=True)
        with self.assertRaises(ValueError):
            enabled(torch.zeros(2, 4, 128))

    def test_rng_restore_and_patience(self) -> None:
        """CPU随机流精确恢复；保存的早停状态为本轮更新后。"""
        state = capture_rng()
        expected = (random.random(), np.random.random(), torch.rand(4))
        restore_rng(state)
        actual = (random.random(), np.random.random(), torch.rand(4))
        self.assertEqual(expected[0:2], actual[0:2])
        self.assertTrue(torch.equal(expected[2], actual[2]))
        self.assertEqual(updated_patience(60, 3, 59), dict(best=60, no_improve=4))
        self.assertEqual(updated_patience(60, 3, 61), dict(best=61, no_improve=0))
        with self.assertRaises(ValueError):
            restore_rng({})

    def test_optimizer_scheduler_resume_next_step(self) -> None:
        """实际模型保存并严格恢复后，下一步参数和学习率一致。"""
        import io
        model = self.model(True).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
        points = torch.rand(2, 16, 128)
        points[:, 10:] = 1
        target = torch.tensor([1, 2])
        def step(net: torch.nn.Module, opt: torch.optim.Optimizer,
                 schedule: torch.optim.lr_scheduler.LRScheduler) -> None:
            """执行一轮合成CPU批次，使用真实分类器与AdamW。"""
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(net(points), target).backward()
            opt.step()
            schedule.step()
        step(model, optimizer, scheduler)
        buffer = io.BytesIO()
        torch.save(dict(net=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), rng=capture_rng(), epoch=0), buffer)
        step(model, optimizer, scheduler)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=False)
        resumed = self.model(True).train()
        resumed.load_state_dict(saved['net'], strict=True)
        opt = torch.optim.AdamW(resumed.parameters(), lr=.001, weight_decay=.0001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
        opt.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['scheduler'])
        restore_rng(saved['rng'])
        step(resumed, opt, schedule)
        self.assertEqual(optimizer.param_groups[0]['lr'], opt.param_groups[0]['lr'])
        for key, expected in model.state_dict().items():
            self.assertTrue(torch.equal(expected, resumed.state_dict()[key]), key)

    def test_raw_ema_evaluation_restore(self) -> None:
        """评估入口实际重建默认骨干及历史投影，raw/EMA都严格加载。"""
        from evaluate import restore
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'checkpoint.pth'
            model = FECNet(101, use_tore_history=True)
            state = model.state_dict()
            saved = dict(tore_mode='history', num_point=10240, num_category=101)
            torch.save(dict(args=saved, net=state,
                            net_ema={k: v.float() for k, v in state.items()}), path)
            raw, _ = restore(path, 'raw')
            ema, _ = restore(path, 'ema')
            for key, value in state.items():
                self.assertTrue(torch.equal(value, raw.state_dict()[key]), key)
                self.assertTrue(torch.equal(value.float(), ema.state_dict()[key].float()), key)
            saved['tore_mode'] = 'control'
            torch.save(dict(args=saved, net=state), path)
            with self.assertRaises(RuntimeError):
                restore(path, 'raw')


if __name__ == '__main__':
    unittest.main(verbosity=2)
