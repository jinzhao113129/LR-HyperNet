"""串接原型CPU对齐、实际梯度、恢复与状态隔离检查。"""
import copy
import unittest
import torch
from serial_model import (aligned_frames, event_layout, sample_feature_maps,
                          SDNAPointStem, make_serial_model)
from imp_branch import event_frames

torch.set_num_threads(2)


def events(batch=2, count=131):
    """生成含不等长时间段的合法合成事件。"""
    x = torch.rand(batch, 4, count)
    x[:, 3] = torch.where(x[:, 3] > .5, 1., -1.)
    return x


class AlignmentTests(unittest.TestCase):
    """与旧建帧独立比对，并验证时间/空间/通道/样本对应。"""

    def test_original_frame_parity(self):
        x = events()
        frames, _, _ = aligned_frames(x, 16, 16)
        torch.testing.assert_close(frames, event_frames(x, 16, 16), rtol=0, atol=0)
        self.assertEqual(float(frames.sum()), x.shape[0] * x.shape[-1])

    def test_ties_and_inverse_order(self):
        x = events(batch=1, count=19)
        x[:, 0] = 0
        segments, _ = event_layout(x, 16, 16)
        torch.testing.assert_close(segments[0], torch.arange(19) * 16 // 19)
        x[:, 0] = torch.arange(19).flip(0) / 19
        segments, _ = event_layout(x, 16, 16)
        torch.testing.assert_close(segments[0], (torch.arange(19) * 16 // 19).flip(0))

    def test_boundaries_polarity_and_no_reorder(self):
        x = events(batch=1, count=16)
        x[:, 0] = torch.arange(16) / 16
        x[:, 1] = 1
        x[:, 2] = 0
        x[:, 3] = -1
        frames, seg, xy = aligned_frames(x, 16, 16)
        self.assertTrue((xy[:, 0] == 15).all())
        self.assertEqual(float(frames[:, :, 0, 0, 15].sum()), 16.)
        self.assertEqual(float(frames[:, :, 1].sum()), 0.)
        torch.testing.assert_close(seg[0], torch.arange(16))

    def test_bilinear_ramp_time_batch_channels(self):
        t, b, c, y, x = torch.meshgrid(torch.arange(3), torch.arange(2), torch.arange(2),
                                      torch.arange(3), torch.arange(3), indexing='ij')
        maps = (1000*b + 100*t + 10*c + 2*y + x).double()
        segments = torch.tensor([[2, 0, 1], [0, 2, 1]])
        pixels = torch.tensor([[[4, 8, 24], [12, 0, 24]], [[0, 4, 8], [0, 4, 8]]])
        sampled = sample_feature_maps(maps, segments, pixels)
        expected = torch.empty_like(sampled)
        for bb in range(2):
            for cc in range(2):
                for n in range(3):
                    xx, yy = (pixels[bb, :, n].double()/8).clamp(max=2)
                    expected[bb, cc, n] = 1000*bb+100*segments[bb,n]+10*cc+2*yy+xx
        torch.testing.assert_close(sampled, expected, rtol=0, atol=0)

    def test_sampler_gradcheck(self):
        maps = torch.randn(2, 1, 2, 3, 3, dtype=torch.double, requires_grad=True)
        seg = torch.tensor([[0, 1, 0]])
        pix = torch.tensor([[[4, 9, 8], [3, 8, 16]]])
        self.assertTrue(torch.autograd.gradcheck(lambda m: sample_feature_maps(m, seg, pix), (maps,)))

    def test_invalid_input_rejected(self):
        for kind in ('nan', 'polarity', 'coordinate'):
            x = events()
            if kind == 'nan': x[0,0,0] = float('nan')
            if kind == 'polarity': x[0,3,0] = 0
            if kind == 'coordinate': x[0,1,0] = 1.1
            with self.assertRaises(ValueError): aligned_frames(x, 16, 16)


class IntegrationTests(unittest.TestCase):
    """真实SDNA前端与SECNet的小输入计算，非分类训练。"""

    def test_stem_shape_and_repeat_isolation(self):
        stem = SDNAPointStem(tiny=True).eval()
        a, b = events(), events()
        with torch.no_grad():
            first = stem(a)
            stem(b)
            repeated = stem(a)
        self.assertEqual(first.shape, (2, 64, 131))
        torch.testing.assert_close(first, repeated, rtol=0, atol=0)

    def test_batch_isolation_in_eval(self):
        stem = SDNAPointStem(tiny=True).eval()
        a = events()
        with torch.no_grad():
            batch = stem(a)
            single = torch.cat([stem(a[i:i+1]) for i in range(2)])
        torch.testing.assert_close(batch, single, rtol=1e-5, atol=1e-6)

    def test_gradient_into_snn_and_bridge(self):
        torch.manual_seed(42)
        model = make_serial_model(tiny=True).train()
        before = set(model.state_dict())
        data = events(count=128)
        coordinates = data.clone()
        output = model(data)
        torch.nn.functional.cross_entropy(output, torch.tensor([1, 2])).backward()
        self.assertEqual(output.shape, (2, 101))
        for prefix in ('embed_dim.front.', 'embed_dim.projection.', 'classifier.'):
            grads = [p.grad for name,p in model.named_parameters() if name.startswith(prefix) and p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)
        first_conv = model.embed_dim.front[0].proj_conv.weight.grad
        self.assertTrue(torch.isfinite(first_conv).all())
        self.assertGreater(first_conv.abs().sum().item(), 0.)
        self.assertEqual(before, set(model.state_dict()))
        torch.testing.assert_close(data, coordinates, rtol=0, atol=0)

    def test_one_head_no_second_sdna_stage(self):
        model = make_serial_model(tiny=True)
        keys = list(model.state_dict())
        self.assertFalse(any('patch_embed2' in k or 'fusion_head' in k or k.startswith('snn.') for k in keys))
        self.assertTrue(any(k.startswith('classifier.') for k in keys))
        self.assertEqual(len(model.fft_sptaial_list), model.stages)
        self.assertEqual(len(model.fft_temporal_list), model.stages)

    def test_full_strict_reload_rng(self):
        model = make_serial_model(tiny=True).eval()
        other = make_serial_model(tiny=True).eval()
        other.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        x = events(batch=1, count=128)
        with torch.no_grad():
            torch.manual_seed(5)
            first = model(x)
            torch.manual_seed(5)
            second = other(x)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_optimizer_frontend_registered(self):
        model = make_serial_model(tiny=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        ids = {id(p) for group in optimizer.param_groups for p in group['params']}
        self.assertTrue(all(id(p) in ids for p in model.embed_dim.parameters()))

    def test_non_stem_initialization_unchanged(self):
        from FECNet import FECNet
        torch.manual_seed(42)
        reference = FECNet(101, group_number=[96, 48, 24, 12])
        torch.manual_seed(42)
        serial = make_serial_model(tiny=True)
        for name, value in reference.state_dict().items():
            if not name.startswith('embed_dim.'):
                torch.testing.assert_close(value, serial.state_dict()[name], rtol=0, atol=0)

    def test_full_size_stem_10240_points_cpu(self):
        stem = SDNAPointStem(tiny=False).eval()
        with torch.no_grad():
            output = stem(events(batch=1, count=10240))
        self.assertEqual(output.shape, (1, 64, 10240))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
