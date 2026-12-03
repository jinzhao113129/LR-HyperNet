"""第四批组件公式、边界、真实网络梯度与完整状态恢复测试。"""
import ast,copy,math
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from components import TrendAggregation,PolarHarmonicPool,FrequencyPointConv,trend_similarity,calibrated_weights,component_diagnostics
from run import make_model,model_loss,rng_state,restore_rng,ema_update,source_identity
ROOT=Path(__file__).resolve().parent
VARIANTS=('trendcal','php','fdpoint')
torch.set_num_threads(2)
def points(batch=2,count=128):
    x=torch.rand(batch,4,count);x[:,3]=(x[:,3]>.5).float()*2-1
    return x

class FormulaTests(unittest.TestCase):
    """独立循环和复数参考，核对公式、梯度和边界。"""

    def test_trend_scalar_kernel_reference(self):
        history=tuple(torch.randn(2,5,12,dtype=torch.double) for _ in range(3))
        slots=torch.tensor([1,3]);actual=trend_similarity(history,slots)
        expected=torch.zeros_like(actual)
        for b in range(2):
            for g in range(3):
                seq=[[float(h[b,k,4*g:4*g+4].mean()) for h in history] for k in range(5)]
                mean=[sum(s[t] for s in seq)/5 for t in range(3)]
                center=[seq[int(slots[b])][t]-mean[t] for t in range(3)]
                for k in range(5):
                    neighbor=[seq[k][t]-mean[t] for t in range(3)];total=0
                    for t in range(2):
                        a=8*(center[t+1]-center[t]);z=8*(neighbor[t+1]-neighbor[t])
                        total+=(max(-1,min(1,(1+a*z)/math.sqrt((1+a*a)*(1+z*z))))+1)/2
                    expected[b,k,g]=total/2
        torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)

    def test_trend_detached_history_and_fallback(self):
        m=TrendAggregation(12);f=torch.randn(2,5,12,requires_grad=True)
        h=tuple(torch.randn_like(f,requires_grad=True) for _ in range(3))
        out=m(f,h,torch.tensor([0,1]),torch.tensor([True,False]))
        torch.testing.assert_close(out[1],f[1].mean(0),rtol=0,atol=0)
        out.square().sum().backward()
        self.assertTrue(all(x.grad is None for x in h));self.assertTrue(torch.isfinite(f.grad).all())
        self.assertGreater(float(m.a.grad.abs().sum()),0)
        constant=tuple(torch.ones(1,1,12) for _ in range(3))
        y=m(constant[0],constant,torch.tensor([0]),torch.tensor([True]))
        self.assertTrue(torch.isfinite(y).all())

    def test_calibration_loop_reference(self):
        pc=torch.rand(2,7,3,dtype=torch.double)*.8+.1
        a=torch.tensor([1.,.8,1.2],dtype=torch.double);b=torch.zeros(3,dtype=torch.double);c=torch.ones(3,dtype=torch.double)
        actual,_=calibrated_weights(pc,a,b,c);expected=torch.zeros_like(actual)
        for batch in range(2):
            pg=[float(pc[batch,k].mean()) for k in range(7)];mean=sum(pg)/7
            var=sum((x-mean)**2 for x in pg)/6;span=max(pg)-min(pg)
            pn=1 if span<.01 else min(1,max(.001,1-math.exp(-var/(max(span**2/4,.001)+1e-5))))
            power=math.exp(3*(.7-pn))
            for k in range(7):
                for g in range(3):
                    value=float(pc[batch,k,g]);mapped=float(c[g].sigmoid())*(1/(1+math.exp(-float(a[g])*(value-float(b[g]))))-1/(1+math.exp(float(a[g]*b[g]))))
                    expected[batch,k,g]=pg[k]**power*mapped
        torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)

    def test_php_numpy_complex_reference(self):
        import numpy as np
        x=torch.randn(2,3,4,dtype=torch.double,requires_grad=True);out=PolarHarmonicPool()(x)
        expected=[];n,c=3,4;d=math.sqrt(n*n+c*c)
        for sample in x.detach().numpy():
            sample=np.sort(sample,axis=0);coeff=[]
            for p in range(16):
                for q in range(16):
                    total=0j
                    for i in range(n):
                        for j in range(c):
                            xx=(2*i-n+1)/d;yy=(2*j-c+1)/d
                            total+=sample[i,j]*np.exp(-1j*(2*np.pi*p*(xx*xx+yy*yy)+q*np.arctan2(yy,xx)))
                    coeff.append(total*4/(np.pi*n*c))
            expected.append([z.real for z in coeff]+[z.imag for z in coeff])
        torch.testing.assert_close(out,torch.tensor(expected,dtype=torch.double),rtol=1e-10,atol=1e-10)
        out.square().sum().backward();self.assertTrue(torch.isfinite(x.grad).all())

    def test_php_permutation_chunk_and_zero_mode(self):
        x=torch.randn(2,7,8,dtype=torch.double);pool=PolarHarmonicPool();a=pool(x)
        torch.testing.assert_close(a,pool(x[:,torch.randperm(7)]),rtol=0,atol=0)
        torch.testing.assert_close(a,PolarHarmonicPool(chunk=64)(x),rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(a[:,0],x.sum((1,2))*4/(math.pi*7*8))
        torch.testing.assert_close(a[:,256],torch.zeros(2,dtype=torch.double),atol=0,rtol=0)
        self.assertTrue(torch.isfinite(pool(torch.zeros(1,1,1,dtype=torch.double))).all())

    def test_fdconv_independent_weight_and_linear_reference(self):
        conv=nn.Conv1d(96,48,1);m=FrequencyPointConv(conv).eval();op=m.operator
        x=torch.randn(2,96,13,requires_grad=True)
        global_x=x.mean(2,keepdim=True)[...,None]
        channel,filter_,spatial,kernel=op.KSM_Global(global_x)
        local=op.KSM_Local(global_x).reshape(2,1,96,48,1,1).permute(0,1,3,2,4,5).sigmoid()*2
        result=[]
        for b in range(2):
            spectrum=torch.zeros(48,49,dtype=torch.complex64)
            for band in range(2):
                rr,cc=op.indices[0,:,band]
                # indices的形状[2,band,frequency]，每个频点只属于一段。
                values=torch.view_as_complex(op.dft_weight[0])[rr,cc]*op.alpha*kernel[b].reshape(-1)[band]
                spectrum=spectrum.index_put((rr,cc),values)
            weight=torch.fft.irfft2(spectrum,s=(48,96))
            weight=weight*channel[b].reshape(1,96)*filter_[b].reshape(48,1)*local[b].reshape(48,96)
            result.append(F.linear(x[b].T,weight,op.bias).T)
        expected=torch.stack(result);actual=m(x)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
        ga=torch.autograd.grad(actual.square().mean(),x,retain_graph=True)[0]
        gb=torch.autograd.grad(expected.square().mean(),x)[0]
        torch.testing.assert_close(ga,gb,rtol=1e-4,atol=1e-6)

    def test_fdconv_initial_weight_and_point_order(self):
        conv=nn.Conv1d(96,48,1);m=FrequencyPointConv(conv).eval();op=m.operator
        recovered=torch.fft.irfft2(torch.view_as_complex(op.dft_weight[0]),s=(48,96))*(min(48,96)//2)
        torch.testing.assert_close(recovered,conv.weight.squeeze(-1),rtol=1e-5,atol=1e-6)
        x=torch.randn(2,96,13);order=torch.randperm(13)
        torch.testing.assert_close(m(x)[:,:,order],m(x[:,:,order]),rtol=1e-5,atol=1e-5)
        self.assertFalse(hasattr(op,'FBM'));self.assertEqual(op.kernel_num,2)
        self.assertEqual(op.indices.numel(),2*48*49)
        with self.assertRaises(ValueError):m(x.half())

    def test_group_center_metadata(self):
        from modules import LocalGrouper
        g=LocalGrouper(8,12,24);g.record_center_slot=True
        # 特征全相同，KNN存在大量并列；不能假定FPS中心总在组中。
        torch.manual_seed(7);g(torch.rand(2,128,4),torch.ones(2,128,8))
        self.assertEqual(g.center_slot.shape,(24,));self.assertEqual(g.center_present.shape,(24,))
        self.assertTrue(((g.center_slot>=0)&(g.center_slot<24)).all())
        self.assertTrue((~g.center_present).any())


class IntegrationTests(unittest.TestCase):
    """单路边界、原基线一致性和真实网络完整恢复。"""

    def test_source_identity(self):
        """运行源码及配置都在固定清单中。"""
        self.assertTrue(source_identity())

    def test_unchanged_shared_parameters_and_rng(self):
        """完整基线先构造，未替换参数及主随机流保持逐位一致。"""
        torch.manual_seed(42); base = make_model('baseline', tiny=True)
        rng = torch.get_rng_state().clone()
        for variant in VARIANTS:
            torch.manual_seed(42); mod = make_model(variant, tiny=True)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for name, value in mod.state_dict().items():
                original = name.replace('embed_dim.base.', 'embed_dim.')
                if variant=='php' and name.startswith('classifier.1.'):
                    continue
                if original in base.state_dict() and value.shape == base.state_dict()[original].shape:
                    torch.testing.assert_close(value, base.state_dict()[original], rtol=0, atol=0)

    def test_no_snn_gate_or_old_components(self):
        """只有单路SECNet，不叠加前一批三项或双曲/CSA/G16。"""
        for variant in VARIANTS:
            model = make_model(variant, tiny=True)
            self.assertFalse(hasattr(model, 'snn'))
            self.assertFalse(model.use_hyperbolic_gate); self.assertFalse(model.use_cross_space_attention)
            self.assertEqual(len(model.fft_sptaial_list), 3); self.assertEqual(len(model.fft_temporal_list), 3)
            self.assertFalse(any('DifferentialNeighborPool' in type(m).__name__ for m in model.modules()))

    def test_off_path_matches_frozen_baseline(self):
        """不启用新组件时与原FECNet参数和前向逐位一致。"""
        namespace = {}
        source = (ROOT / 'reference/FECNet_original.py').read_text(encoding='utf-8')
        exec(compile(source, 'original_fecnet.py', 'exec'), namespace)
        torch.manual_seed(42); a = make_model('baseline', tiny=True).eval()
        torch.manual_seed(42); b = namespace['FECNet'](num_classes=101, group_number=[96, 48, 24, 12]).eval()
        data = points(1)
        torch.manual_seed(9); ya = a(data)
        torch.manual_seed(9); yb = b(data)
        torch.testing.assert_close(ya, yb, rtol=0, atol=0)

    def test_five_steps_real_secnet_gradients(self):
        """真实小输入单路五步，新增模块和原分类器均有有限非零梯度。"""
        markers = {'trendcal':'aggregation_list.2.a','php':'classifier.1.weight','fdpoint':'conv_list.2.net1.0.operator.dft_weight'}
        for variant in VARIANTS:
            torch.manual_seed(42); model = make_model(variant, tiny=True)
            ids = {id(p) for p in model.parameters()}
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
            names = set()
            for step in range(5):
                optimizer.zero_grad(set_to_none=True)
                logits = model(points()); loss = model_loss(model, logits, torch.tensor([1, 7]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                names.update(n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0)
                optimizer.step()
            self.assertIn(markers[variant], names)
            self.assertTrue(any(n.startswith('classifier.') for n in names))
            self.assertEqual(ids, {id(p) for p in model.parameters()})

    def test_tail_batch_strict_reload_and_no_carry(self):
        """eval支持单条，A→B→A和严格重载后相同FPS种子输出一致。"""
        data = points(1)
        for variant in VARIANTS:
            model = make_model(variant, tiny=True).eval(); other = copy.deepcopy(model)
            other.load_state_dict(model.state_dict(), strict=True)
            torch.manual_seed(8); first = model(data)
            model(points(1)); torch.manual_seed(8)
            torch.testing.assert_close(first, model(data), rtol=0, atol=0)
            torch.manual_seed(8)
            torch.testing.assert_close(first, other(data), rtol=0, atol=0)

    def test_optimizer_scheduler_rng_ema_resume(self):
        """完整训练状态恢复后，下一步模型/EMA/LR与连续训练逐位相同。"""
        for variant in VARIANTS:
            torch.manual_seed(4); a = make_model(variant, tiny=True)
            opt = torch.optim.AdamW(a.parameters(), lr=.001, weight_decay=.0001)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100); ema = copy.deepcopy(a).eval()
            data, labels = points(), torch.tensor([1, 2])
            model_loss(a, a(data), labels).backward(); opt.step(); sch.step(); ema_update(ema, a)
            state = copy.deepcopy((a.state_dict(), opt.state_dict(), sch.state_dict(), rng_state(), ema.state_dict()))
            b = make_model(variant, tiny=True); b.load_state_dict(state[0], strict=True)
            optb = torch.optim.AdamW(b.parameters(), lr=.001, weight_decay=.0001)
            schb = torch.optim.lr_scheduler.CosineAnnealingLR(optb, 100)
            optb.load_state_dict(state[1]); schb.load_state_dict(state[2])
            emab = copy.deepcopy(b).eval(); emab.load_state_dict(state[4], strict=True)
            for model, optimizer, scheduler, average in [(a,opt,sch,ema),(b,optb,schb,emab)]:
                restore_rng(copy.deepcopy(state[3])); optimizer.zero_grad(set_to_none=True)
                model_loss(model, model(data), labels).backward(); optimizer.step(); scheduler.step(); ema_update(average, model)
            self.assertEqual(sch.get_last_lr(), schb.get_last_lr())
            for left, right in [(a,b),(ema,emab)]:
                for name, value in left.state_dict().items():
                    torch.testing.assert_close(value, right.state_dict()[name], rtol=0, atol=0)

    def test_diagnostics_do_not_advance_rng_or_buffers(self):
        """诊断只读最近batch标量，不重复前向或改变BN统计。"""
        for variant in VARIANTS:
            model = make_model(variant, tiny=True).eval(); model(points(1))
            before = copy.deepcopy(model.state_dict()); rng = torch.get_rng_state().clone()
            self.assertTrue(component_diagnostics(model))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for name, value in before.items():
                torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)

    def test_no_external_weights(self):
        """构造过程不下载或读取旧权重。"""
        with patch('torch.load', side_effect=AssertionError('unexpected external weights')):
            for variant in VARIANTS: make_model(variant, tiny=True)


if __name__ == '__main__':
    unittest.main()
