"""接续条件CPU测试，不等待真实作业、不启动任何子进程。"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from queue_after_csa import upstream_status


class QueueTests(unittest.TestCase):
    """正常结束、失败和PID失联必须区别处理。"""

    def test_completed_requires_last_checkpoint(self) -> None:
        """只给completed文字不够，还需零退出和实际last。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = dict(status='completed', returncode=0,
                            command=['python', '--log_dir', 'csa'])
            with self.assertRaises(RuntimeError):
                upstream_status(root, manifest)
            checkpoint = root / 'log/classification/csa/checkpoints/last_checkpoint.pth'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'test-only')
            self.assertEqual(upstream_status(root, manifest), 'completed')

    def test_upstream_failure_never_advances(self) -> None:
        """上游异常不被解释成跑完；非零退出也失败。"""
        for manifest in [dict(status='failed'), dict(status='completed', returncode=1)]:
            with self.assertRaises(RuntimeError):
                upstream_status(Path('.'), manifest)

    def test_missing_pid_is_not_completion(self) -> None:
        """PID消失时等待状态记录，不直接启动后续任务。"""
        manifest = dict(status='running', training_pid=2_000_000_001)
        self.assertEqual(upstream_status(Path('.'), manifest), 'pid_missing')


if __name__ == '__main__':
    unittest.main(verbosity=2)
