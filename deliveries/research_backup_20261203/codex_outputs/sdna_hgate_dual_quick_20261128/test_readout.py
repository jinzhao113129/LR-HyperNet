"""简化尾部读出CPU验证，不占GPU。"""
import importlib.util
from pathlib import Path
import sys
import unittest
import torch
ROOT=Path(__file__).resolve().parent
for p in (ROOT/'bundle',ROOT/'bundle/models'):
    sys.path.insert(0,str(p))
from global_token_readout import GlobalTokenReadout
from FECNet import FECNet

torch.set_num_threads(2)

class Tests(unittest.TestCase):
    """覆盖读出、梯度、参数匹配、关闭一致与严格恢复。"""
    def test_shapes_gradients(self):
        """不同组数与通道均可反传，每个参数有有限梯度。"""
        for c,n in [(8,1),(12,7),(540,32)]:
            for mode in ['attention','mean']:
                m=GlobalTokenReadout(c,mode);x=torch.randn(2,n,c,requires_grad=True)
                y=m(x);self.assertEqual(y.shape,(2,2*c));y.square().mean().backward()
                for p in m.parameters():
                    self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())
    def test_uniform_equivalence(self):
        """零查询时注意力严格退化为同参数平均聚合。"""
        a=GlobalTokenReadout(8,'attention');b=GlobalTokenReadout(8,'mean')
        with torch.no_grad(): a.token.zero_()
        b.load_state_dict(a.state_dict(),strict=True);x=torch.randn(2,5,8)
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
    def test_permutation(self):
        """读出不依赖中心排列。"""
        m=GlobalTokenReadout(8);x=torch.randn(2,5,8)
        torch.testing.assert_close(m(x),m(x[:,torch.tensor([4,2,0,1,3])]))
    def test_matching_parameters(self):
        """注意力/平均结构及参数量一致。"""
        a=GlobalTokenReadout(12);b=GlobalTokenReadout(12,'mean')
        self.assertEqual(list(a.state_dict()),list(b.state_dict()))
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
    def test_disabled_reference(self):
        """关闭时与原模型初始化、随机流和完整前向逐位相同。"""
        path=ROOT/'reference/FECNet_before_readout.py'
        spec=importlib.util.spec_from_file_location('reference_fecnet',path)
        reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
        kw=dict(num_classes=101,group_number=[96,48,24,12])
        torch.manual_seed(42);old=reference.FECNet(**kw).eval();rng=torch.get_rng_state()
        torch.manual_seed(42);new=FECNet(**kw).eval()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(list(old.state_dict()),list(new.state_dict()))
        new.load_state_dict(old.state_dict(),strict=True)
        x=torch.randn(2,4,128)
        torch.manual_seed(17)
        with torch.no_grad(): y=old(x)
        torch.manual_seed(17)
        with torch.no_grad(): z=new(x)
        torch.testing.assert_close(y,z,rtol=0,atol=0)
    def test_full_forward_backward(self):
        """两种开启路径走完骨干、分类器及反传，并严格恢复。"""
        for mode in ['attention','mean']:
            torch.manual_seed(42)
            m=FECNet(num_classes=101,group_number=[96,48,24,12],global_readout=mode)
            y=m(torch.randn(2,4,128));self.assertEqual(y.shape,(2,101))
            torch.nn.functional.cross_entropy(y,torch.tensor([1,2])).backward()
            for p in m.global_readout.parameters():
                self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())
            restored=FECNet(num_classes=101,group_number=[96,48,24,12],global_readout=mode)
            restored.load_state_dict(m.state_dict(),strict=True)

if __name__=='__main__':unittest.main(verbosity=2)
