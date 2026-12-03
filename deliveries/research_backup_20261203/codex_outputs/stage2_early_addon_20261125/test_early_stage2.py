"""提前入口CPU检查，不需要GPU或真实checkpoint。"""
import tempfile
from pathlib import Path
import unittest
from early_stage2 import validate_checkpoint, snapshot, sha256

class Checks(unittest.TestCase):
    """验证不放宽数据和模型边界。"""
    def state(self):
        """构造最小可信配方。"""
        return dict(epoch=35, args=dict(hyperbolic_gate=True, remote_g16=False,
                    ema=0, num_point=10240), data_fingerprint='abc')
    def test_accept(self):
        """第36轮允许提前验证。"""
        validate_checkpoint(self.state(),36,'abc')
    def test_reject_epoch(self):
        """轮数不符明确失败。"""
        with self.assertRaises(ValueError): validate_checkpoint(self.state(),42,'abc')
    def test_reject_data(self):
        """不同划分不允许提取。"""
        with self.assertRaises(ValueError): validate_checkpoint(self.state(),36,'other')
    def test_reject_recipe(self):
        """额外G16和EMA均被拒绝。"""
        for key,value in [('remote_g16',True),('ema',.999),('num_point',8192)]:
            s=self.state(); s['args'][key]=value
            with self.assertRaises(ValueError): validate_checkpoint(s,36,'abc')
    def test_snapshot(self):
        """复制一致且不可覆盖。"""
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp)/'a',Path(temp)/'b'; a.write_bytes(b'test')
            self.assertEqual(snapshot(a,b),sha256(a))
            with self.assertRaises(FileExistsError): snapshot(a,b)

if __name__=='__main__': unittest.main(verbosity=2)
