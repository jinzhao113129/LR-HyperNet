"""分析工具CPU合成测试，不含真实实验成绩。"""
from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np
import torch
from analyze_stage2 import group_windows, mcnemar, paired_interval, predictions, infer

class IdentityClassifier(torch.nn.Module):
    """以特征前101维构造确定性logits。"""
    def forward(self,x):
        """返回前101维。"""
        return x[:,:101]

class MeanHead(torch.nn.Module):
    """测试用均值logits，不是实际融合头。"""
    def forward(self,x):
        """对三窗求平均。"""
        return x[:,:,:101].mean(1)

class Checks(unittest.TestCase):
    """配对、缺格、重复及统计公式检查。"""
    def make(self,path,windows=None,labels=None):
        """写乱序但完整的两个记录。"""
        with h5py.File(path,'w') as f:
            f['feat']=np.arange(6*1080,dtype='f4').reshape(6,1080)
            f['mark']=np.array([2,1,2,1,2,1])
            f['window']=np.array([2,1,0,0,1,2] if windows is None else windows)
            f['label']=np.array([3,4,3,4,3,4] if labels is None else labels)
            f['variant']=np.zeros(6,dtype='i8')
    def test_complete(self):
        """乱序按mark、window正确配对。"""
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'x.h5';self.make(p);x,y,ids=group_windows(p)
            self.assertEqual(x.shape,(2,3,1080));self.assertEqual(ids.tolist(),[1,2])
            self.assertEqual(y.tolist(),[4,3]);self.assertEqual(x[0,0,0],3*1080)
    def test_missing_duplicate(self):
        """同窗重复导致另一窗缺失，必须报错。"""
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'x.h5';self.make(p,[2,1,0,0,0,2])
            with self.assertRaises(ValueError):group_windows(p)
    def test_label_conflict(self):
        """同记录标签冲突必须报错。"""
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'x.h5';self.make(p,labels=[3,4,5,4,3,4])
            with self.assertRaises(ValueError):group_windows(p)
    def test_nonfinite(self):
        """非有限特征拒绝进入推理。"""
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'x.h5';self.make(p)
            with h5py.File(p,'a') as f:f['feat'][0,0]=np.nan
            with self.assertRaises(ValueError):group_windows(p)
    def test_statistics(self):
        """三个单向差异精确双侧p=.25；无差异p=1。"""
        y=np.array([0,0,0]);a=np.array([0,0,0]);b=np.array([1,1,1])
        self.assertEqual(mcnemar(a,b,y)['exact_two_sided_p'],.25)
        self.assertEqual(mcnemar(a,a,y)['exact_two_sided_p'],1.)
        self.assertEqual(paired_interval(a,b,y),[100.,100.])
    def test_prediction_routes(self):
        """验证三个单窗、平均概率及融合头都输出同样条数。"""
        x=np.zeros((2,3,1080),dtype='f4');x[:,:,1]=10
        pred,logits=predictions(IdentityClassifier(),MeanHead(),x,2)
        self.assertEqual(logits.shape,(2,3,101))
        for v in pred.values():self.assertEqual(v.tolist(),[1,1])
    def test_probability_not_logit_mean(self):
        """构造概率平均与logit平均不同，防止写错平均对象。"""
        x=np.zeros((1,3,1080),dtype='f4')-100
        x[:,:,0]=[100,0,0];x[:,:,1]=[0,2,2]
        pred,_=predictions(IdentityClassifier(),MeanHead(),x,2)
        self.assertEqual(pred['probability_mean'].tolist(),[1])
        self.assertEqual(pred['learned_head'].tolist(),[0])
    def test_eval_no_bn_update(self):
        """推理关闭dropout且不更新BN统计。"""
        model=torch.nn.Sequential(torch.nn.BatchNorm1d(1080),torch.nn.Dropout(.5),torch.nn.Linear(1080,101))
        before=model[0].running_mean.clone();x=np.ones((4,1080),dtype='f4')
        a=infer(model,x,2);b=infer(model,x,2)
        self.assertTrue(torch.equal(before,model[0].running_mean));np.testing.assert_array_equal(a,b)

if __name__=='__main__':unittest.main(verbosity=2)
