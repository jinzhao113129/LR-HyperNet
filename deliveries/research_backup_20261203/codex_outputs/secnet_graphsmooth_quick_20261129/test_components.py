"""第二批单路组件：作者算子、稠密参考、边界和真实网络续训验收。"""
from __future__ import annotations

import ast
import copy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from components import GatedConvBlock, GeometryAggregation, SmoothedGrouper, component_diagnostics
from graph_smoothing import graph_smoothing_indices, _compute_A_D
from run import make_model, model_loss, rng_state, restore_rng, ema_update, source_identity

ROOT = Path(__file__).resolve().parent
VARIANTS = ('graphsmooth', 'geoprime', 'gatedconv')
torch.set_num_threads(2)


def points(batch: int = 2, count: int = 128) -> torch.Tensor:
    """生成合法t/x/y/p；仅测试接口，不作为分类效果证据。"""
    x = torch.rand(batch, 4, count)
    x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
    return x


class FormulaTests(unittest.TestCase):
    """独立稠密图、作者卷积和聚合参考，不用训练准确率判公式。"""

    def test_mutual_graph_dense_normalization(self):
        knn = torch.tensor([[[0,1,2],[1,0,3],[2,0,3],[3,1,2]]])
        a,d,w = _compute_A_D(knn)
        dense = torch.zeros(4,4); dense.scatter_(1, knn[0], 1)
        dense = dense * dense.T
        degree = dense.sum(1).clamp_min(1)
        norm = dense / (degree[:,None] * degree[None,:]).sqrt()
        torch.testing.assert_close(d[0],degree)
        torch.testing.assert_close(w[0],norm.gather(1,knn[0]))

    def test_paths_equal_dense_without_pruning(self):
        knn = torch.tensor([[[0,1,2],[1,0,3],[2,0,4],[3,1,4],[4,2,3]]])
        _,degree,w = _compute_A_D(knn)
        dense = torch.zeros(5,5).scatter(1,knn[0],w[0])
        kernel = torch.eye(5); term = torch.eye(5)
        for _ in range(3):
            term = term @ (.5*dense); kernel += term
        actual = graph_smoothing_indices(knn,steps=3,k=3,max_candidates=100)[0]
        chosen = kernel.gather(1,actual)
        threshold = kernel.topk(3,dim=-1).values[:,-1:]
        self.assertTrue((chosen >= threshold-1e-6).all())
        self.assertTrue((actual.sort(-1).values[:,1:] != actual.sort(-1).values[:,:-1]).all())

    def test_isolated_nodes_and_batch_independence(self):
        single = torch.arange(5).reshape(1,5,1)
        torch.testing.assert_close(graph_smoothing_indices(single),single)
        knn = torch.stack([single[0],single[0]])
        torch.testing.assert_close(graph_smoothing_indices(knn)[0],single[0])

    def test_gated_conv_author_reference(self):
        tree = ast.parse((ROOT/'reference/mambaout.py').read_text())
        node = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GatedCNNBlock')
        ns=dict(torch=torch,nn=nn,partial=partial,DropPath=lambda p:nn.Identity())
        exec(compile(ast.Module(body=[node],type_ignores=[]),'author.py','exec'),ns)
        module=GatedConvBlock(24).double()
        author=ns['GatedCNNBlock'](24,expansion_ratio=1/3,kernel_size=7,conv_ratio=module.conv_channels/24).double()
        author.conv=nn.Conv2d(module.conv_channels,module.conv_channels,(1,7),padding=(0,3),groups=module.conv_channels).double()
        state=module.state_dict(); state['conv.weight']=state['conv.weight'].unsqueeze(2)
        author.load_state_dict(state,strict=True)
        a=torch.randn(2,24,13,dtype=torch.double,requires_grad=True); b=a.detach().clone().requires_grad_()
        ya=module(a); yb=author(b.transpose(1,2).unsqueeze(1)).squeeze(1).transpose(1,2)
        torch.testing.assert_close(ya,yb,atol=1e-12,rtol=1e-12)
        ya.square().sum().backward();yb.square().sum().backward()
        torch.testing.assert_close(a.grad,b.grad,atol=1e-11,rtol=1e-11)

    def test_geometry_reference_and_gradient(self):
        m=GeometryAggregation(12).double()
        f=torch.randn(2,7,12,dtype=torch.double,requires_grad=True); g=torch.rand(2,7,4,dtype=torch.double)
        rel=g[...,:3]-g[...,:3].mean(1,keepdim=True)
        corrected=rel+m.offset(f-f.mean(1,keepdim=True))
        local=F.gelu(m.space(torch.cat([rel[...,1:],corrected[...,1:]],-1))+m.time(torch.cat([rel[...,:1],corrected[...,:1]],-1)))
        context=F.gelu(m.context(local)).max(1,keepdim=True).values.expand_as(local)
        logits=m.fuse(torch.cat([local,context],-1))
        sums=[]
        for c in range(12):
            alpha=logits[:,:,c].softmax(1)
            values=m.value(f)[:,:,c]+m.position_space(rel[...,1:])[:,:,c]+m.position_time(rel[...,:1])[:,:,c]
            sums.append((alpha*values).sum(1))
        expected=m.norm(torch.stack(sums,-1))+f.mean(1)
        torch.testing.assert_close(m(f,g),expected)
        m(f,g).square().sum().backward()
        self.assertTrue(torch.isfinite(f.grad).all());self.assertGreater(float(f.grad.abs().sum()),0)

    def test_geometry_translation_polarity_and_permutation(self):
        m=GeometryAggregation(12).eval();f=torch.randn(2,9,12);g=torch.rand(2,9,4)
        y=m(f,g); shift=torch.tensor([.3,.2,-.1,0.])
        torch.testing.assert_close(y,m(f,g+shift),atol=1e-5,rtol=1e-5)
        order=torch.randperm(9)
        torch.testing.assert_close(y,m(f[:,order],g[:,order]),atol=1e-5,rtol=1e-5)
        g[:,:,3]*=-1
        torch.testing.assert_close(y,m(f,g),atol=0,rtol=0)
        torch.testing.assert_close(m.offset[-1].weight,torch.zeros_like(m.offset[-1].weight))

    def test_graph_grouper_shape_fps_rng(self):
        from modules import LocalGrouper
        base=LocalGrouper(12,8,12);mod=SmoothedGrouper(copy.deepcopy(base))
        xyz=torch.rand(2,24,4);features=torch.rand(2,24,12,requires_grad=True)
        torch.manual_seed(8);base(xyz,features);rng=torch.get_rng_state().clone()
        torch.manual_seed(8);coords,out=mod(xyz,features)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(out.shape,(2,8,12,28));self.assertEqual(coords.shape,(2,8,4))
        self.assertEqual(set(base.state_dict()),set(mod.state_dict()))
        out.square().sum().backward();self.assertTrue(torch.isfinite(features.grad).all())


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
        markers = {'graphsmooth':'local_grouper_list.2.fps_parameter', 'geoprime':'aggregation_list.2.fuse.weight',
                   'gatedconv':'conv_list.2.conv.weight'}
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
