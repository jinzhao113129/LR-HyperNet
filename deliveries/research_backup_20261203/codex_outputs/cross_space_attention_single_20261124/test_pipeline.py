"""验证自动接续的验收门槛与batch冻结，不启动服务器作业。"""
from pathlib import Path
import sys
import unittest

from benchmark_batches import select_recipe
from launch_common import build_command
from test_component import trainer_args


class PipelineTests(unittest.TestCase):
    """确保无法通过的测速不会启动训练，三臂使用同一配方。"""

    def test_common_recipe(self) -> None:
        """16超显存则选择8；缺臂不允许误选，使用最慢臂吞吐。"""
        rows = []
        for batch in (4, 8, 16):
            for variant in ('baseline', 'euclidean', 'hyperbolic'):
                rows.append(dict(batch=batch, variant=variant, total_memory_bytes=100,
                                 result=dict(mean_seconds_warm=1. if batch == 4 else 1.5,
                                             peak_including_diagnostics_bytes=95 if batch == 16 else 50,
                                             peak_reserved_bytes=95 if batch == 16 else 50)))
        recipe = select_recipe(rows)
        self.assertEqual((recipe['batch'], recipe['grad_accum']), (8, 4))
        self.assertEqual(select_recipe(rows[:3])['batch'], 4)
        with self.assertRaises(RuntimeError):
            select_recipe(rows[:2])

    def test_speed_gate(self) -> None:
        """超过20%耗时门槛就停止，不悄悄绕过预注册。"""
        rows = [dict(batch=4, variant=v, total_memory_bytes=100,
                     result=dict(mean_seconds_warm=1. if v == 'baseline' else 1.3,
                                 peak_including_diagnostics_bytes=50, peak_reserved_bytes=50))
                for v in ('baseline', 'euclidean', 'hyperbolic')]
        with self.assertRaises(RuntimeError):
            select_recipe(rows)

    def test_batch_passthrough(self) -> None:
        """冻结batch后三臂均保持有效batch32。"""
        for batch in (4, 8, 16):
            for variant in ('baseline', 'euclidean', 'hyperbolic'):
                args = trainer_args(build_command('pilot', variant, Path('/data'),
                                                   'pilot', sys.executable, batch=batch))
                self.assertEqual(args.batch_size, batch)
                self.assertEqual(args.batch_size * args.grad_accum, 32)

    def test_single_recipe(self) -> None:
        """单组模式只测双曲CSA，不要求无CSA或欧式版结果。"""
        rows = [dict(batch=b, variant='hyperbolic', total_memory_bytes=100,
                     result=dict(mean_seconds_warm=1. if b == 4 else 1.5,
                                 peak_including_diagnostics_bytes=95 if b == 16 else 50,
                                 peak_reserved_bytes=95 if b == 16 else 50))
                for b in (4, 8, 16)]
        recipe = select_recipe(rows, variants=('hyperbolic',))
        self.assertEqual((recipe['batch'], recipe['grad_accum']), (8, 4))


if __name__ == '__main__':
    unittest.main(verbosity=2)
