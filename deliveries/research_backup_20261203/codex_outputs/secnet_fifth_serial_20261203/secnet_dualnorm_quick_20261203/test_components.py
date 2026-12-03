"""第五批数学公式、实际骨干梯度、状态与接口回归。"""
import copy
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from components import (exterior_angle_cosine, HyperbolicAngularHead, FeatureDualNorm,
                        ConjunctiveMIL, component_diagnostics)
from run import make_model, model_loss, ema_update

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
VARIANTS = ('hypangle', 'dualnorm', 'pointmil')


def points(batch=2, count=128):
    """生成合法事件小输入；t/x/y在[0,1]、极性为正负1。"""
    values = torch.rand(batch, 4, count)
    values[:, 3] = (values[:, 3] > .5).float() * 2 - 1
    return values


class FormulaTests(unittest.TestCase):
    def test_hyperbolic_angle_scalar_reference(self):
        p = torch.randn(4, 7, dtype=torch.double) * .08
        x = torch.randn(3, 7, dtype=torch.double) * .15
        actual = exterior_angle_cosine(p, x)
        reference = torch.empty_like(actual)
        for b in range(3):
            for k in range(4):
                pn = float(p[k].norm()); xn = float(x[b].norm())
                dot = float(sum(p[k, j] * x[b, j] for j in range(7)))
                distance = math.sqrt(sum(float(p[k, j] - x[b, j])**2 for j in range(7)))
                value = (dot*(1+pn**2)-pn**2*(1+xn**2))/(pn*distance*math.sqrt(1+pn**2*xn**2-2*dot))
                reference[b, k] = max(-1+1e-6, min(1-1e-6, value))
        torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)

    def test_hyperbolic_no_batch_contamination(self):
        head = HyperbolicAngularHead(12, 5, 8).double()
        x = torch.randn(4, 12, dtype=torch.double)
        whole = head(x)
        separate = torch.cat([head(v[None]) for v in x])
        torch.testing.assert_close(whole, separate, rtol=1e-10, atol=1e-10)
        self.assertFalse(torch.allclose(whole, torch.nn.functional.normalize(head.projection(x), dim=-1) @ torch.nn.functional.normalize(head.prototypes, dim=-1).T / .1))

    def test_hyperbolic_boundaries_and_gradcheck(self):
        p = torch.randn(3, 5, dtype=torch.double)*.1
        x = (torch.randn(2, 5, dtype=torch.double)*.15).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda z:exterior_angle_cosine(p,z), (x,)))
        for value in (torch.zeros_like(p), p.clone(), p*3):
            value.requires_grad_(); output=exterior_angle_cosine(p,value)
            output.sum().backward()
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_hyperbolic_fixed_buffers(self):
        head = HyperbolicAngularHead(12,5,8)
        before={n:b.clone() for n,b in head.named_buffers()}
        opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.1)
        for _ in range(5):
            opt.zero_grad();head(torch.randn(3,12)).square().mean().backward();opt.step()
        for n,b in head.named_buffers():torch.testing.assert_close(b,before[n],rtol=0,atol=0)
        self.assertTrue((head.ball_features(torch.randn(3,12)).norm(dim=-1)<1).all())

    def test_dualnorm_author_lmgs_reference(self):
        g=torch.randn(2,3,4,6,dtype=torch.double);a=torch.randn(2,3,6,dtype=torch.double)
        m=FeatureDualNorm(6).double();ng,na=m(g,a)
        delta=g-a[:,:,None]
        std=delta.reshape(2,-1).std(-1).reshape(2,1,1,1)
        eg=delta/(std+1e-5)
        d=a[:,:,None]-eg.mean(2,keepdim=True)
        ea=(d/(d.reshape(2,-1).std(-1).reshape(2,1,1,1)+1e-5)).squeeze(2)
        torch.testing.assert_close(ng,eg,rtol=0,atol=0)
        torch.testing.assert_close(na,ea,rtol=0,atol=0)

    def test_dualnorm_no_batch_or_neighbor_order_dependence(self):
        m=FeatureDualNorm(6).double();g=torch.randn(2,3,4,6,dtype=torch.double);a=torch.randn(2,3,6,dtype=torch.double)
        ng,na=m(g,a);order=torch.tensor([3,1,0,2]);pg,pa=m(g[:,:,order],a)
        torch.testing.assert_close(pg,ng[:,:,order]);torch.testing.assert_close(pa,na)
        one=m(g[:1],a[:1]);torch.testing.assert_close(one[0],ng[:1]);torch.testing.assert_close(one[1],na[:1])
        zero=torch.zeros_like(g,requires_grad=True);anchor=torch.zeros_like(a,requires_grad=True)
        x,y=m(zero,anchor);(x.sum()+y.sum()).backward()
        self.assertTrue(torch.isfinite(zero.grad).all());self.assertTrue(torch.isfinite(anchor.grad).all())

    def test_mil_exact_evidence_sum(self):
        m=ConjunctiveMIL(12,5,8).double().eval();x=torch.randn(2,7,12,dtype=torch.double)
        a,z=m.evidence(x);expected=torch.stack([sum(a[b,i]*z[b,i] for i in range(7))/7 for b in range(2)])
        torch.testing.assert_close(m(x),expected)
        torch.testing.assert_close(m(x[:,torch.randperm(7)]),m(x))
        self.assertTrue(((a>0)&(a<1)).all())

    def test_mil_is_not_classify_pooled_features(self):
        m=ConjunctiveMIL(12,5,8).eval();x=torch.randn(2,7,12)
        a,z=m.evidence(x)
        self.assertFalse(torch.allclose(m(x),m.classifier((a*x).mean(1))))


class IntegrationTests(unittest.TestCase):
    def test_shared_initialization_and_rng(self):
        torch.manual_seed(42);base=make_model('baseline',tiny=True);rng=torch.get_rng_state().clone()
        for variant in VARIANTS:
            torch.manual_seed(42);model=make_model(variant,tiny=True)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for name,value in model.state_dict().items():
                key=name.replace('local_grouper_list.2.base.','local_grouper_list.2.')
                if key in base.state_dict() and value.shape==base.state_dict()[key].shape:
                    torch.testing.assert_close(value,base.state_dict()[key],rtol=0,atol=0)

    def test_off_path_original_forward(self):
        namespace={};source=(ROOT/'reference/FECNet_original.py').read_text(encoding='utf-8')
        exec(compile(source,'original_fecnet.py','exec'),namespace)
        torch.manual_seed(42);a=make_model('baseline',tiny=True).eval()
        torch.manual_seed(42);b=namespace['FECNet'](num_classes=101,group_number=[96,48,24,12]).eval()
        data=points(1);torch.manual_seed(9);ya=a(data);torch.manual_seed(9);yb=b(data)
        torch.testing.assert_close(ya,yb,rtol=0,atol=0)

    def test_same_fps_knn_and_coordinates(self):
        torch.manual_seed(42);base=make_model('baseline',tiny=True).eval()
        torch.manual_seed(42);new=make_model('dualnorm',tiny=True).eval()
        coords=torch.rand(2,48,4);features=torch.randn(2,48,268)
        torch.manual_seed(5);bc,bf=base.local_grouper_list[-1](coords,features)
        torch.manual_seed(5);nc,nf=new.local_grouper_list[-1](coords,features)
        torch.testing.assert_close(nc,bc,rtol=0,atol=0)
        torch.testing.assert_close(nf[...,268:272],bf[...,268:272],rtol=0,atol=0)
        self.assertFalse(torch.equal(nf[...,:268],bf[...,:268]))

    def test_five_optimizer_steps_gradient_and_shapes(self):
        markers={'hypangle':'classifier.5.projection.weight',
                 'dualnorm':'local_grouper_list.2.normalizer.anchor_scale',
                 'pointmil':'global_readout.attention.0.weight'}
        for variant in VARIANTS:
            model=make_model(variant,tiny=True);optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            seen=False
            for _ in range(5):
                optimizer.zero_grad();y=model(points());self.assertEqual(y.shape,(2,101))
                loss=model_loss(model,y,torch.tensor([1,2]));loss.backward()
                grad=dict(model.named_parameters())[markers[variant]].grad
                seen|=grad is not None and bool(grad.abs().sum()>0)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                optimizer.step()
            self.assertTrue(seen,variant)

    def test_strict_state_and_optimizer_ema_resume(self):
        for variant in VARIANTS:
            torch.manual_seed(42);a=make_model(variant,tiny=True)
            opt=torch.optim.AdamW(a.parameters(),lr=.001);ema=copy.deepcopy(a).eval()
            opt.zero_grad();a(points()).square().mean().backward();opt.step();ema_update(ema,a)
            b=make_model(variant,tiny=True);b.load_state_dict(copy.deepcopy(a.state_dict()),strict=True)
            ob=torch.optim.AdamW(b.parameters(),lr=.001);ob.load_state_dict(copy.deepcopy(opt.state_dict()))
            data=points();state=torch.get_rng_state().clone()
            opt.zero_grad();a(data).square().mean().backward();opt.step()
            torch.set_rng_state(state);ob.zero_grad();b(data).square().mean().backward();ob.step()
            for n,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[n],rtol=0,atol=0)
            with self.assertRaises(RuntimeError):b.load_state_dict({},strict=True)

    def test_diagnostics_and_no_external_weights(self):
        with patch('torch.load',side_effect=AssertionError('no pretrained loading')):
            for variant in VARIANTS:
                m=make_model(variant,tiny=True).eval();m(points(1));before=copy.deepcopy(m.state_dict());rng=torch.get_rng_state().clone()
                self.assertTrue(component_diagnostics(m));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                for n,v in m.state_dict().items():torch.testing.assert_close(v,before[n],rtol=0,atol=0)
                self.assertFalse(hasattr(m,'snn'));self.assertFalse(m.use_hyperbolic_gate)
                self.assertFalse(m.use_cross_space_attention)
                self.assertEqual(len(m.fft_sptaial_list),3);self.assertEqual(len(m.fft_temporal_list),3)


if __name__=='__main__':unittest.main()
