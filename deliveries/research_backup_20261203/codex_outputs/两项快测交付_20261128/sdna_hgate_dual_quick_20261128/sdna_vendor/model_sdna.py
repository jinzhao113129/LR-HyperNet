import torch
import torch.nn as nn
import torch.nn.functional as F
# 接口适配：不依赖timm/SpikingJelly/CuPy；所有构造占位LIF必须被官方iLIF替换。
from .compat import (MultiStepLIFNode, MultiStepParametricLIFNode,
                     to_2tuple, trunc_normal_, register_model, _cfg, create_model)
from functools import partial
from .ilif import MultiStepMultiSpikeNode

__all__ = ['QKFormer_enat_dil', 'QKFormer_enat_localsdsa',
           'QKFormer_enat_ilif', 'QKFormer_enat_localsdsa_ilif',
           'QKFormer_enat_ilif_gatefix', 'QKFormer_enat_localsdsa_ilif_gatefix']

_LIF_TYPES = (MultiStepLIFNode, MultiStepParametricLIFNode)


def _lif(v_threshold=1.0):
    return MultiStepLIFNode(tau=2.0, v_threshold=v_threshold,
                            detach_reset=True, backend='cupy')


# --------------------------------------------------------------------------- #
#  SDNA attention
# --------------------------------------------------------------------------- #
class Spiking_Elwise_NAT_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, neighborhood_size=(3, 3), dilation=1,
                 n_groups=None, use_rpb=False, op_mode='pair'):
        super().__init__()
        self.op_mode = op_mode             # 'pair' (per-neighbour NAT) | 'local_sdsa' (pool-then-gate)
        self.dim = dim
        self.num_heads = num_heads
        _ks = neighborhood_size if isinstance(neighborhood_size, (tuple, list)) \
            else (neighborhood_size, neighborhood_size)
        self.kh, self.kw = _ks[0], _ks[1]
        self.ks2 = self.kh * self.kw
        self.dilation = int(dilation)
        self.nk = self.ks2                 # neighbours per query
        self.ph = (self.kh // 2) * self.dilation
        self.pw = (self.kw // 2) * self.dilation
        self.scale = 1.0 / float(self.nk)
        self.spike_driven = False          # eval-only, see enable_spike_driven
        self.ilif_D = 4

        if n_groups in (None, 0) or int(n_groups) >= dim:
            self.H, self.head_dim = dim, 1
        else:
            assert dim % int(n_groups) == 0, f"dim {dim} % n_groups {n_groups}"
            self.H, self.head_dim = int(n_groups), dim // int(n_groups)
        self.multihead = self.head_dim > 1

        self.use_rpb = bool(use_rpb)
        if self.use_rpb:
            Hr = self.H if self.multihead else 1
            self.rpb = nn.Parameter(torch.zeros(Hr, self.nk))
            trunc_normal_(self.rpb, std=0.02)

        self.q_conv = nn.Conv1d(dim, dim, 1, 1, bias=False)
        self.k_conv = nn.Conv1d(dim, dim, 1, 1, bias=False)
        self.v_conv = nn.Conv1d(dim, dim, 1, 1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.k_bn = nn.BatchNorm1d(dim)
        self.v_bn = nn.BatchNorm1d(dim)
        self.q_lif = _lif()
        self.k_lif = _lif()
        self.v_lif = _lif()
        self.att_lif = _lif(v_threshold=0.5)
        self.gate_bn = None                # set by _add_gate_bn (`_gatefix`)
        self.proj_conv = nn.Conv1d(dim, dim, 1, 1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = _lif()

    def _gate(self, x):
        """att_lif on the gate input, BN-calibrated first if `_gatefix`."""
        if self.gate_bn is not None:
            T, B, C = x.shape[0], x.shape[1], x.shape[2]
            rest = x.shape[3:]
            x = self.gate_bn(x.reshape(T * B, C, -1)).reshape(T, B, C, *rest)
        return self.att_lif(x)

    def _prod(self, A, Bn):
        """Hadamard of two spike tensors; min-coincidence under spike_driven."""
        if not self.spike_driven:
            return A * Bn
        D = float(self.ilif_D)
        return torch.minimum((A * D).round(), (Bn * D).round()) / D

    def _gather(self, S):
        """(T,B,C,H,W) -> (T,B,C,nk,N); "same" padding keeps N fixed."""
        T, B, C, H, W = S.shape
        N = H * W
        Sf = S.reshape(T * B, C, H, W)
        return F.unfold(Sf, (self.kh, self.kw),
                        dilation=(self.dilation, self.dilation),
                        padding=(self.ph, self.pw)).view(T, B, C, self.nk, N)

    def forward(self, x):
        T, B, C, H, W = x.shape
        N = H * W
        x_for_qkv = x.flatten(3).flatten(0, 1)
        Q = self.q_lif(self.q_bn(self.q_conv(x_for_qkv)).reshape(T, B, C, N))
        K = self.k_lif(self.k_bn(self.k_conv(x_for_qkv)).reshape(T, B, C, N))
        V = self.v_lif(self.v_bn(self.v_conv(x_for_qkv)).reshape(T, B, C, N))

        if self.op_mode == 'local_sdsa':
            # Linear SDNA: pool K*V over the window, spike it, gate by Q.
            M = self._prod(K, V).reshape(T, B, C, H, W)
            M_nb = self._gather(M)                       # (T,B,C,nk,N)
            L = M_nb.sum(dim=3) * self.scale             # (T,B,C,N)  local mean
            L_spk = self._gate(L)
            ctx = self._prod(Q, L_spk)                   # (T,B,C,N)
        else:
            K_nb = self._gather(K.reshape(T, B, C, H, W))    # (T,B,C,nk,N)
            V_nb = self._gather(V.reshape(T, B, C, H, W))
            Q_b = Q.reshape(T, B, C, 1, N)
            scores = self._prod(Q_b, K_nb)                   # (T,B,C,nk,N)

            if self.multihead:
                hd = self.head_dim
                sh = scores.reshape(T, B, self.H, hd, self.nk, N).sum(dim=3) / hd
                if self.use_rpb:
                    sh = sh + self.rpb.view(1, 1, self.H, self.nk, 1)
                attn_h = self.att_lif(sh)                    # (T,B,H,nk,N)
                attn = attn_h.unsqueeze(3).expand(-1, -1, -1, hd, -1, -1).reshape(T, B, C, self.nk, N)
            else:
                if self.use_rpb:
                    scores = scores + self.rpb.view(1, 1, 1, self.nk, 1)
                attn = self._gate(scores)

            ctx = self._prod(attn, V_nb).sum(dim=3) * self.scale  # (T,B,C,N)
        out = self.proj_bn(self.proj_conv(ctx.reshape(T * B, C, N))).reshape(T, B, C, H, W)
        return self.proj_lif(out)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.mlp1_conv = nn.Conv2d(in_features, hidden_features, 1, 1)
        self.mlp1_bn = nn.BatchNorm2d(hidden_features)
        self.mlp1_lif = _lif()
        self.mlp2_conv = nn.Conv2d(hidden_features, out_features, 1, 1)
        self.mlp2_bn = nn.BatchNorm2d(out_features)
        self.mlp2_lif = _lif()
        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        T, B, C, H, W = x.shape
        x = self.mlp1_conv(x.flatten(0, 1))
        x = self.mlp1_bn(x).reshape(T, B, self.c_hidden, H, W)
        x = self.mlp1_lif(x)
        x = self.mlp2_conv(x.flatten(0, 1))
        x = self.mlp2_bn(x).reshape(T, B, self.c_output, H, W)
        x = self.mlp2_lif(x)
        return x



_OP_MODES = ('pair', 'local_sdsa')


def _parse_op_modes(op_mode, n_stages=2):
    """'a,b' -> (a, b); a bare 'a' -> (a, a). This backbone has 2 stages."""
    if isinstance(op_mode, (list, tuple)):
        ops = list(op_mode)
    else:
        ops = [o.strip() for o in str(op_mode).split(',') if o.strip()]
    if len(ops) == 1:
        ops = ops * n_stages
    assert len(ops) == n_stages, f"need {n_stages} op_modes, got {ops}"
    for o in ops:
        assert o in _OP_MODES, f"unknown op_mode '{o}', expected one of {_OP_MODES}"
    return tuple(ops)



class SpikingneighborTransformer(nn.Module):
    """[+CPE] -> x + sdna(x) -> x + mlp(x)."""
    def __init__(self, dim, num_heads, neighborhood_size=(3, 3), dilation=1,
                 n_groups=None, pos_mode='none', op_mode='pair', mlp_ratio=4.):
        super().__init__()
        self.use_cpe = pos_mode in ('cpe', 'both')
        if self.use_cpe:
            self.cpe_conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
            self.cpe_bn = nn.BatchNorm2d(dim)
        self.ssa = Spiking_Elwise_NAT_Attention(
            dim, num_heads=num_heads, neighborhood_size=neighborhood_size,
            dilation=dilation, n_groups=n_groups,
            use_rpb=pos_mode in ('rpb', 'both'), op_mode=op_mode)
        self.mlp = MLP(dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x):
        if self.use_cpe:
            T, B, C, H, W = x.shape
            x = x + self.cpe_bn(self.cpe_conv(x.flatten(0, 1))).reshape(T, B, C, H, W)
        x = x + self.ssa(x)
        x = x + self.mlp(x)
        return x


# --------------------------------------------------------------------------- #
#  DVS stem + downsample
# --------------------------------------------------------------------------- #
class PatchEmbedInit(nn.Module):
    """DVS stem: 128x128 -> 16x16 via three stride-2 maxpools."""
    def __init__(self, img_size_h=128, img_size_w=128, in_channels=2, embed_dims=128):
        super().__init__()
        self.proj_conv = nn.Conv2d(in_channels, embed_dims // 8, 3, 1, 1, bias=False)
        self.proj_bn = nn.BatchNorm2d(embed_dims // 8)
        self.proj_lif = _lif()
        self.proj1_conv = nn.Conv2d(embed_dims // 8, embed_dims // 4, 3, 1, 1, bias=False)
        self.proj1_bn = nn.BatchNorm2d(embed_dims // 4)
        self.maxpool1 = nn.MaxPool2d(3, 2, 1)
        self.proj1_lif = _lif()
        self.proj2_conv = nn.Conv2d(embed_dims // 4, embed_dims // 2, 3, 1, 1, bias=False)
        self.proj2_bn = nn.BatchNorm2d(embed_dims // 2)
        self.maxpool2 = nn.MaxPool2d(3, 2, 1)
        self.proj2_lif = _lif()
        self.proj3_conv = nn.Conv2d(embed_dims // 2, embed_dims, 3, 1, 1, bias=False)
        self.proj3_bn = nn.BatchNorm2d(embed_dims)
        self.maxpool3 = nn.MaxPool2d(3, 2, 1)
        self.proj3_lif = _lif()
        self.proj_res_conv = nn.Conv2d(embed_dims // 4, embed_dims, 1, 4, 0, bias=False)
        self.proj_res_bn = nn.BatchNorm2d(embed_dims)
        self.proj_res_lif = _lif()

    def forward(self, x):
        T, B, C, H, W = x.shape
        x = self.proj_conv(x.flatten(0, 1))
        x = self.proj_bn(x).reshape(T, B, -1, H, W)
        x = self.proj_lif(x).flatten(0, 1).contiguous()
        x = self.proj1_conv(x)
        x = self.proj1_bn(x)
        x = self.maxpool1(x).reshape(T, B, -1, H // 2, W // 2).contiguous()
        x = self.proj1_lif(x).flatten(0, 1).contiguous()
        x_feat = x
        x = self.proj2_conv(x)
        x = self.proj2_bn(x)
        x = self.maxpool2(x).reshape(T, B, -1, H // 4, W // 4).contiguous()
        x = self.proj2_lif(x).flatten(0, 1).contiguous()
        x = self.proj3_conv(x)
        x = self.proj3_bn(x)
        x = self.maxpool3(x).reshape(T, B, -1, H // 8, W // 8).contiguous()
        x = self.proj3_lif(x)
        x_feat = self.proj_res_conv(x_feat)
        x_feat = self.proj_res_bn(x_feat).reshape(T, B, -1, H // 8, W // 8).contiguous()
        x_feat = self.proj_res_lif(x_feat)
        return x + x_feat


class PatchEmbeddingStage(nn.Module):
    """Halve H,W, double channels (embed//2 -> embed)."""
    def __init__(self, embed_dims=256):
        super().__init__()
        self.proj_conv = nn.Conv2d(embed_dims // 2, embed_dims, 3, 1, 1, bias=False)
        self.proj_bn = nn.BatchNorm2d(embed_dims)
        self.proj_lif = _lif()
        self.proj4_conv = nn.Conv2d(embed_dims, embed_dims, 3, 1, 1, bias=False)
        self.proj4_bn = nn.BatchNorm2d(embed_dims)
        self.proj4_maxpool = nn.MaxPool2d(3, 2, 1)
        self.proj4_lif = _lif()
        self.proj_res_conv = nn.Conv2d(embed_dims // 2, embed_dims, 1, 2, 0, bias=False)
        self.proj_res_bn = nn.BatchNorm2d(embed_dims)
        self.proj_res_lif = _lif()

    def forward(self, x):
        T, B, C, H, W = x.shape
        x = x.flatten(0, 1).contiguous()
        x_feat = x
        x = self.proj_conv(x)
        x = self.proj_bn(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif(x).flatten(0, 1).contiguous()
        x = self.proj4_conv(x)
        x = self.proj4_bn(x)
        x = self.proj4_maxpool(x).reshape(T, B, -1, H // 2, W // 2).contiguous()
        x = self.proj4_lif(x)
        x_feat = self.proj_res_conv(x_feat)
        x_feat = self.proj_res_bn(x_feat).reshape(T, B, -1, H // 2, W // 2).contiguous()
        x_feat = self.proj_res_lif(x_feat)
        return x + x_feat


def _parse_dil2(dilations, fallback=1):
    """Per-stage (2-stage) dilation. None/int/'d1,d2'/list -> (d1, d2)."""
    if dilations is None:
        return int(fallback), int(fallback)
    if isinstance(dilations, str):
        dilations = [int(p) for p in dilations.replace(' ', '').split(',') if p != '']
    if isinstance(dilations, int):
        return int(dilations), int(dilations)
    dilations = list(dilations)
    if len(dilations) == 1:
        return int(dilations[0]), int(dilations[0])
    return int(dilations[0]), int(dilations[1])


class vit_snn(nn.Module):
    def __init__(self, img_size_h=128, img_size_w=128, in_channels=2, num_classes=10,
                 embed_dims=256, num_heads=16, mlp_ratios=1, depths=4, T=16,
                 neighborhood_size=(3, 3), dilation=1, dilations=None,
                 pos_mode='none', enat_heads=None, op_mode='pair',
                 pretrained_cfg=None, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.T = T
        self.pos_mode = pos_mode
        self.op_mode = op_mode
        o1, o2 = _parse_op_modes(op_mode, n_stages=2)
        self.op_modes = (o1, o2)
        ng = None if enat_heads in (None, 0, '') else int(enat_heads)
        self.enat_heads = ng
        d1, d2 = _parse_dil2(dilations, dilation)   # per-stage dilation (s1, s2)
        self.dilations = (d1, d2)

        self.patch_embed1 = PatchEmbedInit(img_size_h, img_size_w, in_channels, embed_dims // 2)
        self.stage1 = nn.ModuleList([SpikingneighborTransformer(
            dim=embed_dims // 2, num_heads=num_heads, neighborhood_size=neighborhood_size,
            dilation=d1, n_groups=ng, pos_mode=pos_mode, op_mode=o1,
            mlp_ratio=mlp_ratios)
            for _ in range(1)])
        self.patch_embed2 = PatchEmbeddingStage(embed_dims)
        self.stage2 = nn.ModuleList([SpikingneighborTransformer(
            dim=embed_dims, num_heads=num_heads, neighborhood_size=neighborhood_size,
            dilation=d2, n_groups=ng, pos_mode=pos_mode, op_mode=o2,
            mlp_ratio=mlp_ratios)
            for _ in range(max(1, depths - 2))])
        self.head = nn.Linear(embed_dims, num_classes) if num_classes > 0 else nn.Identity()
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x = self.patch_embed1(x)
        for blk in self.stage1:
            x = blk(x)
        x = self.patch_embed2(x)
        for blk in self.stage2:
            x = blk(x)
        return x.flatten(3).mean(3)

    def forward(self, x):
        x = x.permute(1, 0, 2, 3, 4)          # [B,T,C,H,W] -> [T,B,C,H,W]
        x = self.forward_features(x)
        return self.head(x.mean(0))


def _swap_lif_to_ilif(model, D=4, membrane=True, leaky=True):
    to_swap = []
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, _LIF_TYPES):
                to_swap.append((parent, name, float(child.v_threshold)))
    for parent, name, v_threshold in to_swap:
        setattr(parent, name, MultiStepMultiSpikeNode(
            D=D, v_threshold=v_threshold, membrane=membrane, leaky=leaky))
    model.num_ilif_neurons = len(to_swap)
    model.ilif_D = D
    return model


def enable_spike_driven(model, on=True, D=None):
    """Eval-only diagnostic: make attention compute the binary AND-accumulate the
    deployed network would, to probe the integer-vs-spike gap. Leave OFF to train
    and to reproduce reported accuracy."""
    D = D if D is not None else getattr(model, 'ilif_D', 4)
    n = 0
    for m in model.modules():
        if isinstance(m, Spiking_Elwise_NAT_Attention):
            m.spike_driven = bool(on)
            m.ilif_D = D
            n += 1
    model.spike_driven_attn = n
    return model


def attach_firing_hooks(model):
    """Eval-only: firing rate over every spiking neuron (binary LIF and iLIF).
    Returns (stats, handles). After the loop:
      mean_rate   = stats['rate']/stats['count']            output in [0,1]
      mean_spikes = stats['spikes']/stats['count']          integer spike count
      sparsity    = 1 - stats['nonzero']/stats['count']     silent fraction"""
    stats = {'rate': 0.0, 'spikes': 0.0, 'nonzero': 0.0, 'count': 0.0, 'nodes': 0}
    handles = []

    def _mk(node):
        Dn = float(getattr(node, 'D', 1))           # iLIF: D ; binary LIF: 1

        def _hook(mod, inp, out):
            with torch.no_grad():
                stats['rate'] += out.sum().item()               # mean output (rate, [0,1])
                stats['spikes'] += (out * Dn).sum().item()      # integer spike count
                stats['nonzero'] += (out > 0).float().sum().item()
                stats['count'] += out.numel()
        return _hook

    for m in model.modules():
        if isinstance(m, (MultiStepLIFNode, MultiStepParametricLIFNode, MultiStepMultiSpikeNode)):
            handles.append(m.register_forward_hook(_mk(m)))
            stats['nodes'] += 1
    return stats, handles


def attach_sop_hooks(model, D=4):
    """Eval-only: spike-driven energy. Hooks every Conv2d/Linear and accumulates
    SOP = (mean input spike-count) * MACs. Returns (stats, handles); afterwards
    SOP/MAC = stats['sop']/stats['mac']. Treats every Conv/Linear input as spikes,
    which slightly over-counts residual-stream convs but does so for every model."""
    import torch.nn as nn
    stats = {'sop': 0.0, 'mac': 0.0, 'layers': 0}
    handles = []

    def _mk(layer, kind):
        def _hook(mod, inp, out):
            with torch.no_grad():
                x = inp[0].float()
                if kind == 'conv':
                    macs = out.numel() * (mod.in_channels // mod.groups) \
                        * mod.kernel_size[0] * mod.kernel_size[1]
                    d_eff = 1.0 if mod.in_channels <= 2 else float(D)   # event input = binary
                else:
                    macs = out.numel() * mod.in_features
                    d_eff = float(D)
                stats['sop'] += x.mean().item() * d_eff * macs
                stats['mac'] += macs
        return _hook

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_mk(m, 'conv'))); stats['layers'] += 1
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_mk(m, 'linear'))); stats['layers'] += 1
    return stats, handles


def _build(num_classes=11, **kwargs):
    kwargs.setdefault('embed_dims', 256)
    kwargs.setdefault('num_heads', 16)
    kwargs.setdefault('mlp_ratios', 1)
    kwargs.setdefault('depths', 4)
    kwargs.setdefault('neighborhood_size', (3, 3))
    return vit_snn(in_channels=2, num_classes=num_classes,
                   norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


@register_model
def QKFormer_enat_dil(pretrained=False, **kwargs):
    """Pairwise SDNA, plain binary LIF (no-iLIF ablation arm)."""
    model = _build(**kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def QKFormer_enat_ilif(pretrained=False, ilif_d=4, ilif_membrane=True, ilif_leaky=True, **kwargs):
    """Pairwise SDNA + iLIF (membrane default: DVS T is real event time)."""
    kwargs.pop('region_grid', None)
    model = _swap_lif_to_ilif(_build(**kwargs), D=ilif_d,
                              membrane=ilif_membrane, leaky=ilif_leaky)
    model.default_cfg = _cfg()
    return model


@register_model
def QKFormer_enat_localsdsa_ilif(pretrained=False, ilif_d=4, ilif_membrane=True, ilif_leaky=True, **kwargs):
    """Linear SDNA + iLIF. Identical to QKFormer_enat_ilif except
    op_mode='local_sdsa', so the pair is a single-variable comparison."""
    kwargs.pop('region_grid', None)
    kwargs['op_mode'] = 'local_sdsa'
    model = _swap_lif_to_ilif(_build(**kwargs), D=ilif_d,
                              membrane=ilif_membrane, leaky=ilif_leaky)
    model.default_cfg = _cfg()
    return model


def _add_gate_bn(model):
    """`_gatefix`: BatchNorm the gate input so the tiny Q*K / pooled K*V product
    can reach att_lif's 0.5 threshold instead of starving on sparse events."""
    n = 0
    for m in model.modules():
        if isinstance(m, Spiking_Elwise_NAT_Attention) and m.op_mode in ('pair', 'local_sdsa'):
            m.gate_bn = nn.BatchNorm1d(m.dim)
            n += 1
    model.num_gate_bn = n
    return model


@register_model
def QKFormer_enat_ilif_gatefix(pretrained=False, ilif_d=4, ilif_membrane=True, ilif_leaky=True, **kwargs):
    """Pairwise SDNA + iLIF + gate BN (+2*dim params per attention)."""
    kwargs.pop('region_grid', None)
    model = _swap_lif_to_ilif(_build(**kwargs), D=ilif_d,
                              membrane=ilif_membrane, leaky=ilif_leaky)
    _add_gate_bn(model)
    model.default_cfg = _cfg()
    return model


@register_model
def QKFormer_enat_localsdsa_ilif_gatefix(pretrained=False, ilif_d=4, ilif_membrane=True, ilif_leaky=True, **kwargs):
    """Linear SDNA + iLIF + gate BN (+2*dim params per attention)."""
    kwargs.pop('region_grid', None)
    kwargs['op_mode'] = 'local_sdsa'
    model = _swap_lif_to_ilif(_build(**kwargs), D=ilif_d,
                              membrane=ilif_membrane, leaky=ilif_leaky)
    _add_gate_bn(model)
    model.default_cfg = _cfg()
    return model




if __name__ == '__main__':
    x = torch.randn(2, 16, 2, 128, 128)   # [B,T,C,H,W]
    cfgs = [
        ('2D none', 'QKFormer_enat_ilif', dict(pos_mode='none')),
        ('2D rpb', 'QKFormer_enat_ilif', dict(pos_mode='rpb')),
        ('2D cpe', 'QKFormer_enat_ilif', dict(pos_mode='cpe')),
        ('2D both+mh8', 'QKFormer_enat_ilif', dict(pos_mode='both', enat_heads=8)),
        ('linear cpe', 'QKFormer_enat_localsdsa_ilif', dict(pos_mode='cpe')),
        ('linear gatefix', 'QKFormer_enat_localsdsa_ilif_gatefix', dict(pos_mode='cpe')),
    ]
    for name, fn, kw in cfgs:
        m = create_model(fn, pretrained=False, drop_rate=0, drop_path_rate=0.1,
                         drop_block_rate=None, dilation=2, ilif_membrane=True, **kw)
        m.eval()
        y = m(x)
        print(f"{name:14s} | {fn:18s} | ok {tuple(y.shape)} | iLIF {m.num_ilif_neurons} "
              f"| params(M) {round(sum(p.numel() for p in m.parameters())/1e6,3)}")


@register_model
def QKFormer_enat_localsdsa(pretrained=False, **kwargs):
    """Linear SDNA, plain binary LIF (matched to QKFormer_enat_dil)."""
    kwargs.pop('region_grid', None)
    kwargs['op_mode'] = 'local_sdsa'
    model = _build(**kwargs)
    model.default_cfg = _cfg()
    return model
