"""启动接续安全边界CPU测试，不发起训练。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import launch_common
from launch_common import build_command
from gpu_runtime import choose_gpu
from run_pipeline import previous_completed

class Tests(unittest.TestCase):
    """协议隔离、前序状态、源码一致与设备限制。"""
    def test_commands(self):
        """各模式配方相同，只改变global_readout。"""
        cmds=[]
        for mode in ['baseline','attention','mean']:
            cmd=build_command('pilot',mode,Path('/data'),'test','python',42,8)
            self.assertNotIn('--cross_space_attention',cmd)
            self.assertNotIn('--hyperbolic_gate',cmd)
            self.assertNotIn('--remote_g16',cmd)
            self.assertEqual(cmd[cmd.index('--grad_accum')+1],'4')
            cmds.append(cmd[:-2])
        self.assertEqual(cmds[0],cmds[1]);self.assertEqual(cmds[1],cmds[2])
    def test_no_upstream_failure_pass(self):
        """失败显式终止，运行中保持等待。"""
        with self.assertRaises(RuntimeError):previous_completed({'phase':'failed'},Path('/a'))
        self.assertFalse(previous_completed({'phase':'tore_smoke_and_train'},Path('/a')))
    def test_completion_needs_checkpoint(self):
        """完成必须属于指定前序，且有实际last。"""
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'launch_manifest.json').write_text(json.dumps({'command':['--log_dir','x']}))
            state={'phase':'completed','run_root':str(root)}
            with self.assertRaises(ValueError):previous_completed(state,root)
            target=root/'log/classification/x/checkpoints/last_checkpoint.pth'
            target.parent.mkdir(parents=True);target.write_bytes(b'test')
            self.assertTrue(previous_completed(state,root))
            with self.assertRaises(ValueError):previous_completed(state,root/'other')
    def test_gpu_busy(self):
        """GPU0忙则不切换到未获准GPU1。"""
        rows=[dict(index=0,uuid='GPU-a',compute_busy=True,memory_used_mib=10000,utilization=50),
              dict(index=1,uuid='GPU-b',compute_busy=False,memory_used_mib=10,utilization=0)]
        with self.assertRaises(RuntimeError):choose_gpu(rows,'0')
    def test_source_guard(self):
        """使用临时文件验证篡改被拒绝，不改实际源码。"""
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);f=p/'test.py';f.write_text('original')
            manifest={'test.py':{'sha256':launch_common.file_hash(f)}}
            (p/'source_manifest.json').write_text(json.dumps(manifest))
            with patch.object(launch_common,'PACKET',p):
                launch_common.verify_sources();f.write_text('changed')
                with self.assertRaises(ValueError):launch_common.verify_sources()

if __name__=='__main__':unittest.main(verbosity=2)
