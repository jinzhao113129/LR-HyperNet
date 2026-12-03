"""CPU模拟GPU释放状态，不占实际GPU或启动训练。"""
from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from wait_gpu_idle import main


class LaunchGateTests(unittest.TestCase):
    """等待只能观察，不凭估时跳过实际空闲检查。"""

    def test_busy_gpu_times_out(self) -> None:
        """存在计算进程时必须超时失败，不启动其他东西。"""
        gpu = dict(index=0, compute_busy=True, memory_used_mib=37, utilization=0)
        with patch.object(sys, 'argv', ['wait_gpu_idle.py']), \
             patch('wait_gpu_idle.inventory', return_value=[gpu]) as inventory, \
             patch('wait_gpu_idle.time.monotonic', side_effect=[0, 0, 121]), \
             patch('wait_gpu_idle.time.sleep'):
            with self.assertRaises(SystemExit):
                main()
            self.assertEqual(inventory.call_count, 1)

    def test_two_consecutive_idle_checks(self) -> None:
        """利用率残留会延后接续，之后需连续两次实际空闲。"""
        busy = dict(index=0, compute_busy=False, memory_used_mib=37, utilization=90)
        free = dict(index=0, compute_busy=False, memory_used_mib=37, utilization=0)
        with patch.object(sys, 'argv', ['wait_gpu_idle.py']), \
             patch('wait_gpu_idle.inventory', side_effect=[[busy], [free], [free]]) as inventory, \
             patch('wait_gpu_idle.time.monotonic', return_value=0), \
             patch('wait_gpu_idle.time.sleep') as sleep:
            main()
            self.assertEqual(inventory.call_count, 3)
            self.assertEqual(sleep.call_count, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
