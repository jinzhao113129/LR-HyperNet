"""第四批：层内趋势聚合、极谐波读出、权重频域动态卷积，独立安装。"""
from __future__ import annotations

import math
import torch
from torch import nn


def trend_similarity(history: tuple, slots: torch.Tensor, scale: float = 8.) -> torch.Tensor:
    """按作者CUDA核计算4通道均值轨迹的[1,斜率]夹角，不反传轨迹。"""
    with torch.no_grad():
        states = torch.stack([x.detach() for x in history], dim=2)
        b,k,l,c = states.shape
        if c % 4 or l < 2:
            raise ValueError('Need C divisible by four and at least two states')
        seq = states.reshape(b,k,l,c//4,4).mean(-1)
        seq = seq - seq.mean(1,keepdim=True)
        slopes = seq.diff(dim=2) * scale
        anchor = slopes[torch.arange(b,device=slots.device),slots][:,None]
        cosine = (1 + anchor * slopes) / ((1 + anchor.square()) * (1 + slopes.square())).sqrt()
        return ((cosine.clamp(-1,1) + 1) * .5).mean(2).clamp(0,1)


def calibrated_weights(pc, a, b, c):
    """作者Python校准链：组内方差Pn、幂校准pg与可学习sigmoid映射。"""
    pc = torch.where((pc == 1).all(-1,keepdim=True), pc.new_tensor(.5), pc)
    pg = pc.mean(-1)
    variance = pg.var(1,keepdim=True) if pg.shape[1]>1 else torch.zeros_like(pg)
    span = pg.amax(1,keepdim=True) - pg.amin(1,keepdim=True)
    upper = (span.square()/4).clamp_min(1e-3)
    pn = (1-torch.exp(-variance/(upper+1e-5))).clamp(1e-3,1)
    pn = torch.where(span<.01,torch.ones_like(pn),pn)
    gamma = torch.exp(3*(.7-pn))
    point = pg.pow(gamma)
    channel = c.sigmoid() * ((a*(pc-b)).sigmoid()-(-a*b).sigmoid())
    return point[...,None]*channel, pn


class TrendAggregation(nn.Module):
    """PointCRA启发的末阶段层内趋势校准；历史由本次前向显式传入。"""
    returns_features = True
    needs_history = True

    def __init__(self, channels):
        """固定G=4、scale=8，采用作者a/b/c初值，不加新损失。"""
        super().__init__()
        if channels % 4: raise ValueError('C must divide four')
        self.a = nn.Parameter(torch.ones(channels//4))
        self.b = nn.Parameter(torch.zeros(channels//4))
        self.c = nn.Parameter(torch.ones(channels//4))

    def forward(self, features, history, slots, present):
        """[BS,K,C]→[BS,C]；中心缺席时回退组均值，不编造中心。"""
        pc = trend_similarity(history,slots)
        weight,pn = calibrated_weights(pc,self.a,self.b,self.c)
        b,k,c = features.shape
        pooled = (features.reshape(b,k,c//4,4)*weight[...,None]).reshape(b,k,c).mean(1)
        self.last_missing_center = (~present).float().mean()
        self.last_homogeneity = pn.detach().mean()
        return torch.where(present[:,None],pooled,features.mean(1))


class PolarHarmonicPool(nn.Module):
    """PHP式1–8：每通道排序后对特征矩阵做固定PCET，实虚拼接。"""

    def __init__(self, modes=16, chunk=8):
        """16×16复系数，分块只省临时显存，不减少模式。"""
        super().__init__()
        self.modes,self.chunk = modes,chunk

    def forward(self, features):
        """[B,N,C]→[B,512]；极坐标来自矩阵索引，不是物理事件坐标。"""
        values = features.sort(dim=1,stable=True).values
        _,n,c = values.shape
        denominator = math.sqrt(n*n+c*c)
        x = (2*torch.arange(n,device=values.device,dtype=values.dtype)-n+1)/denominator
        y = (2*torch.arange(c,device=values.device,dtype=values.dtype)-c+1)/denominator
        r2 = x[:,None].square()+y[None,:].square()
        theta = torch.atan2(y[None,:],x[:,None])
        modes = torch.arange(self.modes,device=values.device,dtype=values.dtype)
        orders = modes.repeat_interleave(self.modes)
        repeats = modes.repeat(self.modes)
        real,imag = [],[]
        for start in range(0,len(orders),self.chunk):
            phase = 2*math.pi*orders[start:start+self.chunk,None,None]*r2 + repeats[start:start+self.chunk,None,None]*theta
            real.append(torch.einsum('bnc,fnc->bf',values,phase.cos()))
            imag.append(-torch.einsum('bnc,fnc->bf',values,phase.sin()))
        descriptor = torch.cat([torch.cat(real,1),torch.cat(imag,1)],1)*(4/(math.pi*n*c))
        self.last_rms = descriptor.detach().square().mean().sqrt()
        return descriptor


class FrequencyPointConv(nn.Module):
    """作者FDConv1×1适配：动态调制权重矩阵频率，输入无需像素网格。"""

    def __init__(self, original):
        """复制原卷积初始W/b后转DFT；固定2个完整频段，FP32。"""
        super().__init__()
        from fdconv_operator import FDConv
        if original.kernel_size != (1,) or original.groups!=1:
            raise ValueError('Only original dense 1x1 convolution is supported')
        self.operator = FDConv(original.in_channels,original.out_channels,1,
            bias=original.bias is not None,kernel_num=2,convert_param=False,
            param_ratio=1,param_reduction=1.,kernel_temp=1.,temp=1.,use_ksm_local=True)
        with torch.no_grad():
            self.operator.weight.copy_(original.weight[...,None])
            if original.bias is not None:self.operator.bias.copy_(original.bias)
        self.operator.convert2dftweight(True)

    def forward(self, x):
        """[B,C,S]扩为[B,C,S,1]，动态1×1不会混合不同中心位置。"""
        if x.dtype != torch.float32:raise ValueError('Frozen FDConv pilot is FP32 only')
        return self.operator(x[...,None]).squeeze(-1)


def install_component(model, variant):
    """先初始化同一旧骨干，分派只安装一种新组件且隔离初始化随机流。"""
    if variant=='off':return model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(291201)
        if variant=='trendcal':
            model.aggregation_list[-1] = TrendAggregation(model.feature_list[-1])
            model.local_grouper_list[-1].record_center_slot = True
        elif variant=='php':
            model.global_readout_mode = 'php'
            model.global_readout = PolarHarmonicPool()
            old = model.classifier[1]
            model.classifier[1] = nn.Linear(512,old.out_features,bias=old.bias is not None)
        elif variant=='fdpoint':
            model.conv_list[-1].net1[0] = FrequencyPointConv(model.conv_list[-1].net1[0])
        else:raise ValueError('Unknown fourth-batch job')
    return model


def component_diagnostics(model):
    """读取最近batch标量，不重复前向或改变随机状态。"""
    result={}
    for name,module in model.named_modules():
        if isinstance(module,TrendAggregation):
            result[name]=dict(missing_center_fraction=float(getattr(module,'last_missing_center',0)),pn=float(getattr(module,'last_homogeneity',0)))
        elif isinstance(module,PolarHarmonicPool):
            result[name]=dict(coefficient_rms=float(getattr(module,'last_rms',0)),modes=module.modes)
        elif isinstance(module,FrequencyPointConv):
            result[name]=dict(kernel_bands=2,activation_fbm=False,fp32_only=True)
    return result
