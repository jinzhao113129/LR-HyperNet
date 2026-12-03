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
from components import (EventCoordinateEmbedding, AnisotropicPointEncoding,
                        OccupiedCellConvolution, AttenFeed, quantized_coordinates,
                        event_order, reliability_features, coalesce_cells, component_diagnostics)
from run import make_model, model_loss, rng_state, restore_rng, ema_update, source_identity

ROOT = Path(__file__).resolve().parent
VARIANTS = ('ece', 'acpe', 'attenfeed')
torch.set_num_threads(2)


def points(batch: int = 2, count: int = 128) -> torch.Tensor:
    """生成合法t/x/y/p；仅测试接口，不作为分类效果证据。"""
    x = torch.rand(batch, 4, count)
    x[:, 3] = (x[:, 3] > .5).float() * 2 - 1
    return x


def author_class(name: str, extra: dict | None = None) -> type:
    """从固定作者源码抽取类，不导入Mamba/spconv/CUDA依赖。"""
    tree = ast.parse((ROOT / 'reference/point_event.py').read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    namespace = dict(torch=torch, nn=nn, PointModule=nn.Module, Point=SimpleNamespace,
                     offset2bincount=lambda offset: torch.diff(F.pad(offset, (1, 0))))
    namespace.update(extra or {})
    exec(compile(ast.Module(body=[cls], type_ignores=[]), 'point_event.py', 'exec'), namespace)
    return namespace[name]


def dense_conv(features: torch.Tensor, coords: torch.Tensor, weight: torch.Tensor,
               bias: torch.Tensor, grid: tuple, kernel: tuple) -> torch.Tensor:
    """独立F.conv3d稠密参考，最后只取占用单元的输出。"""
    b = int(coords[:, 0].max()) + 1
    dense = features.new_zeros(b, features.shape[1], *grid)
    dense[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]] = features
    padded = tuple(k // 2 for k in kernel)
    result = F.conv3d(dense, weight, bias, padding=padded)
    return result[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]]


class SparseCarrier:
    """只用于作者ACPE公式参考的稀疏载体，不是运行端依赖。"""

    def __init__(self, features, coords=None, grid=None):
        """保存占用单元特征、坐标和网格尺寸。"""
        self.features, self.coords, self.grid = features, coords, grid

    def replace_feature(self, features):
        """按作者接口生成同坐标的新特征对象。"""
        return SparseCarrier(features, self.coords, self.grid)


class DenseSubMReference(nn.Module):
    """作者spconv接口的独立稠密数学参考，不模拟CUDA实现细节。"""

    def __init__(self, cin, cout, kernel_size, padding=None, bias=True, **kwargs):
        """使用真正Conv3d权重布局。"""
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, kernel_size, padding=padding, bias=bias)

    def forward(self, carrier):
        """只保留原占用单元，验证submanifold边界和轴序。"""
        kernel = self.conv.kernel_size
        result = dense_conv(carrier.features, carrier.coords, self.conv.weight,
                            self.conv.bias, carrier.grid, kernel)
        return carrier.replace_feature(result)


class FormulaTests(unittest.TestCase):
    """数学及作者源码核对。"""

    def test_ece_author_forward_and_gradient(self):
        """同序、同BN/Dropout设置时，与作者ECE前向和输入梯度一致。"""
        c, b, n = 8, 2, 13
        ours = EventCoordinateEmbedding(c, dropout=0).double().eval()
        ref = author_class('ECE')(4, c, norm_layer=partial(nn.BatchNorm1d, eps=1e-3, momentum=.01), drop=0).double().eval()
        ref.load_state_dict(ours.state_dict(), strict=True)
        raw = points(b, n).double().requires_grad_()
        order = event_order(raw)
        global_order = (order + torch.arange(b)[:, None] * n).flatten()
        feat = raw[:, [1, 2, 0, 3]].transpose(1, 2)
        feat = torch.cat((feat[..., :3], (feat[..., 3:] + 1) / 2), -1).reshape(-1, 4)
        point = SimpleNamespace(sparse_conv_feat=SparseCarrier(feat),
                                offset=torch.arange(1, b + 1) * n,
                                serialized_order=global_order[None],
                                serialized_inverse=global_order.argsort()[None])
        expected = ref(point).feat.reshape(b, n, c).transpose(1, 2)
        actual = ours(raw)
        torch.testing.assert_close(actual, expected)
        ga = torch.autograd.grad(actual.square().mean(), raw, retain_graph=True)[0]
        gb = torch.autograd.grad(expected.square().mean(), raw)[0]
        torch.testing.assert_close(ga, gb)

    def test_ece_reliability_binary_and_negative_dt(self):
        """二值极性乘积不是正负相同判定，反向时间差按作者置零。"""
        xyz = torch.zeros(1, 3, 4); xyz[:, 2] = torch.tensor([.1, .3, .2, .6])
        xyp = torch.zeros_like(xyz); xyp[:, 2] = torch.tensor([0., 0., 1., 1.])
        result = reliability_features(xyz, xyp)
        torch.testing.assert_close(result[:, 1], torch.tensor([[0., 0., 0., 1.]]))
        self.assertEqual(result[0, 0, 2].item(), 0)
        ref = author_class('ECE')(4, 8, drop=0)
        torch.testing.assert_close(result, ref.build_reliability_feature(xyz, xyp))

    def test_ece_inverse_order_and_permutation(self):
        """不同事件重排后按原索引恢复，不能把排序后特征错配给原坐标。"""
        encoder = EventCoordinateEmbedding(8, dropout=0).eval()
        x = points(2, 23)
        order = event_order(x)
        self.assertTrue(torch.equal(order.sort(1).values, torch.arange(23).expand(2, -1)))
        permutation = torch.randperm(23)
        torch.testing.assert_close(encoder(x), encoder(x[:, :, permutation])[:, :, permutation.argsort()])

    def test_coordinate_axes_endpoints_and_validation(self):
        """输入t/x/y顺序转为x/y/t，不把时间按空间32格处理。"""
        x = torch.tensor([[[1., .5], [0., 1.], [1., 0.], [-1., 1.]]])
        expected = torch.tensor([[[0, 31, 15], [31, 0, 8]]])
        torch.testing.assert_close(quantized_coordinates(x), expected)
        with self.assertRaises(ValueError):
            quantized_coordinates(torch.full((1, 4, 2), float('nan')))

    def test_cell_duplicates_mean_and_batch_isolation(self):
        """同格取均值但样本ID独立；均值对每个原特征分配梯度。"""
        x = torch.zeros(2, 4, 3); x[:, 3] = 1
        features = torch.tensor([[[1., 3., 5.]], [[10., 20., 30.]]], requires_grad=True)
        merged, coords, keys, inverse = coalesce_cells(features, x)
        torch.testing.assert_close(merged.flatten(), torch.tensor([3., 20.]))
        self.assertEqual(keys.numel(), 2)
        self.assertTrue(torch.equal(coords[:, 0], torch.tensor([0, 1])))
        merged.sum().backward()
        torch.testing.assert_close(features.grad, torch.full_like(features, 1 / 3))

    def test_sparse_convolution_dense_reference_and_gradients(self):
        """有空洞/边界/两样本时，独立Conv3d复核空间与时间核及梯度。"""
        grid, c = (3, 4, 5), 2
        coords = torch.tensor([(b, x, y, t) for b in range(2) for x in range(3)
                               for y in range(4) for t in range(5) if (x + y + t) % 3])
        from components import cell_keys
        keys = cell_keys(coords, grid)
        for kind, kernel in [('spatial', (3, 3, 1)), ('temporal', (1, 1, 5))]:
            layer = OccupiedCellConvolution(c, kind, grid).double()
            feat = torch.randn(len(coords), c, dtype=torch.double, requires_grad=True)
            weight = layer.weight.permute(1, 2, 0).reshape(c, c, *kernel)
            expected = dense_conv(feat, coords, weight, layer.bias, grid, kernel)
            actual = layer(feat, coords, keys)
            torch.testing.assert_close(actual, expected)
            ga = torch.autograd.grad(actual.square().sum(), (feat, layer.weight), retain_graph=True)
            gb = torch.autograd.grad(expected.square().sum(), (feat, layer.weight))
            for a, b in zip(ga, gb): torch.testing.assert_close(a, b)

    def test_acpe_author_gate_projection_reference(self):
        """作者ACPE门控/投影与独立稠密SubM参考对齐，残差由调用端添加。"""
        grid, c = (3, 4, 5), 4
        encoder = AnisotropicPointEncoding(c, grid).double()
        raw = points(1, 11).double()
        # 固定不同单元，避免本测试掺入作者未定义的同格均值规则。
        raw[0, 1] = (torch.arange(11) % 3 + .25) / 3
        raw[0, 2] = (torch.arange(11) // 3 + .25) / 4
        features = torch.randn(1, c, 11, dtype=torch.double)
        merged, coords, keys, inverse = coalesce_cells(features, raw, grid)
        ref = author_class('ACPE', dict(spconv=SimpleNamespace(SubMConv3d=DenseSubMReference)))(c).double()
        for kind, kernel in [('spatial', (3, 3, 1)), ('temporal', (1, 1, 5))]:
            own = getattr(encoder, kind + '_conv'); other = getattr(ref, kind + '_conv').conv
            with torch.no_grad():
                other.weight.copy_(own.weight.permute(1, 2, 0).reshape(c, c, *kernel))
                other.bias.copy_(own.bias)
        ref.gate.load_state_dict(encoder.gate.state_dict()); ref.proj.load_state_dict(encoder.proj.state_dict())
        point = SimpleNamespace(feat=merged, sparse_conv_feat=SparseCarrier(merged, coords, grid))
        expected = ref(point).feat[inverse].reshape(1, 11, c).transpose(1, 2) + features
        torch.testing.assert_close(encoder(features, raw), expected)

    def test_acpe_preserves_all_points_and_batch_independence(self):
        """单元广播后仍保留原N个点，eval拼批与逐样本一致。"""
        encoder = AnisotropicPointEncoding(4).eval()
        x, features = points(2, 17), torch.randn(2, 4, 17)
        actual = encoder(features, x)
        expected = torch.cat([encoder(features[i:i+1], x[i:i+1]) for i in range(2)])
        self.assertEqual(actual.shape, features.shape)
        torch.testing.assert_close(actual, expected)

    def test_attenfeed_explicit_equation_and_gradients(self):
        """逐头独立循环核对式4，GELU必须在加权V之前。"""
        module = AttenFeed(12, heads=2, hidden=8).double()
        x = torch.randn(2, 12, 5, dtype=torch.double, requires_grad=True)
        norm = module.norm(x.transpose(1, 2))
        q, k, v = [layer(norm).chunk(2, -1) for layer in (module.q_proj, module.k_proj, module.v_proj)]
        outputs = []
        for head in range(2):
            score = (q[head] @ k[head].transpose(1, 2) / 2).softmax(-1)
            outputs.append(score @ F.gelu(v[head]))
        expected = F.gelu(x.transpose(1, 2) + module.out_proj(torch.cat(outputs, -1))).transpose(1, 2)
        actual = module(x)
        torch.testing.assert_close(actual, expected)
        ga = torch.autograd.grad(actual.square().mean(), (x, module.v_proj.weight), retain_graph=True)
        gb = torch.autograd.grad(expected.square().mean(), (x, module.v_proj.weight))
        for a, b in zip(ga, gb): torch.testing.assert_close(a, b)

    def test_attenfeed_single_token_ffn_and_permutation(self):
        """只有一个中心时退化为V-GELU-O；中心重排保持等变。"""
        module = AttenFeed(8)
        x = torch.randn(2, 8, 1)
        expected = F.gelu(x.transpose(1, 2) + module.out_proj(F.gelu(module.v_proj(module.norm(x.transpose(1, 2))))))
        torch.testing.assert_close(module(x), expected.transpose(1, 2))
        data = torch.randn(2, 8, 7); order = torch.randperm(7)
        torch.testing.assert_close(module(data)[:, :, order], module(data[:, :, order]))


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
        markers = {'ece':'embed_dim.stem_rel.0.weight', 'acpe':'embed_dim.encoder.spatial_conv.weight',
                   'attenfeed':'conv_list.2.q_proj.weight'}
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
