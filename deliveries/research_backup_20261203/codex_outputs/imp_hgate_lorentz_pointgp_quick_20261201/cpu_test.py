"""两项交付的独立CPU验收；不代表完整尺寸GPU或DDP已通过。"""
import copy
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent
FULL = (ROOT / 'train_ddp.py').exists()
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

if FULL:
    from common import build_model, classification_loss, verify_frozen
    def build():
        return build_model(small=True)
    def loss(model, logits, labels):
        t = model.temporal_logits
        return classification_loss(t.flatten(0,1), labels.repeat(t.shape[0]))
else:
    from run import make_model, model_loss, source_identity
    def build():
        return make_model('imp_hgate_lorentz_pointgp', tiny=True)
    loss = model_loss


def points(batch=2):
    """只用于测试接口的合法事件。"""
    x = torch.rand(batch,4,128)
    x[:,3]=(x[:,3]>.5).float()*2-1
    return x


class Tests(unittest.TestCase):
    """检查接入、梯度、时间监督、重载及样本状态隔离。"""

    def test_source(self):
        verify_frozen() if FULL else self.assertTrue(source_identity())

    def test_architecture(self):
        m=build()
        self.assertEqual(len(m.snn.layers)>0,True)
        self.assertEqual(m.secnet.use_hyperbolic_gate,not FULL)
        self.assertEqual(hasattr(m.secnet,'lorentz_global'),not FULL)
        self.assertTrue(m.secnet.aggregation_list[-1].needs_geometry)
        self.assertEqual(len(m.secnet.fft_temporal_list),3)
        self.assertEqual(len(m.secnet.fft_sptaial_list),3)

    def test_five_steps_all_branches(self):
        m=build(); opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
        prefixes=['secnet.','snn.','fusion_head.']
        if not FULL:prefixes+=['secnet.hyper_gates.0.','secnet.hyper_gates.1.','secnet.hyper_gates.2.','secnet.lorentz_global.','secnet.aggregation_list.2.offset.','secnet.aggregation_list.2.fuse.']
        seen=set()
        for _ in range(5):
            opt.zero_grad(set_to_none=True);y=m(points()); l=loss(m,y,torch.tensor([1,7]));l.backward()
            self.assertTrue(torch.isfinite(l));self.assertEqual(y.shape,(2,101))
            for n,p in m.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())
                    if p.grad.abs().sum()>0:
                        seen.update(x for x in prefixes if n.startswith(x))
            opt.step()
        self.assertEqual(seen,set(prefixes))

    def test_temporal_loss(self):
        m=build();y=m(points());labels=torch.tensor([1,7]);t=m.temporal_logits
        self.assertEqual(t.shape,(16,2,101));torch.testing.assert_close(y,t.mean(0))
        if FULL:ce=classification_loss
        else:
            from run import smoothed_ce as ce
        expected=torch.stack([ce(t[i],labels) for i in range(16)]).mean()
        torch.testing.assert_close(loss(m,y,labels),expected)

    def test_three_gates_actually_executed(self):
        if FULL:return
        m=build().eval();called=[]
        hooks=[g.register_forward_hook(lambda _,a,b,i=i:called.append(i)) for i,g in enumerate(m.secnet.hyper_gates)]
        m(points(1))
        for h in hooks:h.remove()
        self.assertEqual(called,[0,1,2])

    def test_tail_and_no_state_carry(self):
        m=build().eval();x=points(1)
        torch.manual_seed(9);a=m(x).detach();m(points(1));torch.manual_seed(9)
        torch.testing.assert_close(a,m(x),rtol=0,atol=0)
        state=copy.deepcopy(m.state_dict());other=build().eval();other.load_state_dict(state,strict=True)
        torch.manual_seed(9);torch.testing.assert_close(a,other(x),rtol=0,atol=0)

    def test_optimizer_resume(self):
        m=build();o=torch.optim.AdamW(m.parameters(),lr=.001);sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,150 if FULL else 100)
        x=points();labels=torch.tensor([1,2]);loss(m,m(x),labels).backward();o.step();sc.step()
        state=copy.deepcopy((m.state_dict(),o.state_dict(),sc.state_dict()));rng=torch.get_rng_state()
        n=build();n.load_state_dict(state[0]);on=torch.optim.AdamW(n.parameters(),lr=.001);sn=torch.optim.lr_scheduler.CosineAnnealingLR(on,150 if FULL else 100)
        on.load_state_dict(state[1]);sn.load_state_dict(state[2])
        for net,opt,sched in [(m,o,sc),(n,on,sn)]:
            torch.set_rng_state(rng);opt.zero_grad(set_to_none=True);loss(net,net(x),labels).backward();opt.step();sched.step()
        self.assertEqual(sc.get_last_lr(),sn.get_last_lr())
        for key,value in m.state_dict().items():torch.testing.assert_close(value,n.state_dict()[key],rtol=0,atol=0)

    def test_frames_and_optional_stage2(self):
        from imp_branch import event_frames
        x=points();f=event_frames(x,size=16);self.assertEqual(f.shape,(16,2,2,16,16));torch.testing.assert_close(f.sum((0,2,3,4)),torch.tensor([128.,128.]))
        if FULL:
            from stage2_pipeline import ThreeWindowHead
            m=build().eval();capture={};hook=m.fusion_head.register_forward_pre_hook(lambda _,i:capture.update(x=i[0].mean(0)))
            m(x);hook.remove();self.assertEqual(capture['x'].shape,(2,512))
            self.assertEqual(ThreeWindowHead()(torch.randn(2,3,512)).shape,(2,101))
            from data_io import ExactEvalSampler
            indexes=[list(ExactEvalSampler(17,i,4)) for i in range(4)]
            merged=sum(indexes,[]);self.assertEqual(sorted(merged),list(range(17)))


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),full_size_gpu='NOT RUN',multi_gpu='NOT RUN',training='NOT RUN')
    (ROOT/'cpu_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
