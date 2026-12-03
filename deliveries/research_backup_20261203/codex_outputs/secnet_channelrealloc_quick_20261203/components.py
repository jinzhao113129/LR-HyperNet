"""第六批独立算子；固定负曲率1，所有参数在欧氏切空间优化。"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def lift(v):
    """空间坐标补时间坐标，返回负曲率1的Lorentz点。"""
    return torch.cat(((1 + v.square().sum(-1, keepdim=True)).sqrt(), v), -1)


def inner(x, y):
    """计算Minkowski内积，保留最后一维。"""
    return (x[..., 1:] * y[..., 1:]).sum(-1, keepdim=True) - x[..., :1] * y[..., :1]


def origin_exp(v):
    """原点指数映射；限制切向半径以避免双曲函数溢出。"""
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    radius = 3 * torch.tanh(n / 3)
    return lift(v * (radius.sinh() / n))


def origin_log(x):
    """原点对数映射，以asinh避免原点acosh梯度奇异。"""
    s = x[..., 1:]
    n = s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return s * (n.asinh() / n)


def centroid(x, dim=0):
    """正权重均值归一到双曲面；不使用绝对值掩盖无效输入。"""
    total = x.mean(dim, keepdim=True)
    return total / (-inner(total, total)).clamp_min(1e-8).sqrt()


def translate(a, x):
    """Lorentz boost左平移，a和x均为双曲点。"""
    at, av = a[..., :1], a[..., 1:]
    xt, xv = x[..., :1], x[..., 1:]
    dot = (av * xv).sum(-1, keepdim=True)
    return torch.cat((at * xt + dot, xv + av * (xt + dot / (at + 1))), -1)


class LorentzResidual(nn.Module):
    """仅替换既有残差相加；质心后乘2匹配平坦极限的求和尺度。"""
    def __init__(self, base, channels):
        """保留原net1/net2和激活，增加可学习正支路权重。"""
        super().__init__()
        self.net1, self.net2, self.act = base.net1, base.net2, base.act
        self.log_weight = nn.Parameter(torch.zeros(()))
        self.register_buffer('coordinate_scale', torch.tensor(math.sqrt(channels)))

    def forward(self, x):
        """输入[B,C,N]，在每点的通道向量上做几何残差。"""
        branch = self.net2(self.net1(x))
        a = origin_exp(x.transpose(1, 2) / self.coordinate_scale)
        b = origin_exp(branch.transpose(1, 2) / self.coordinate_scale)
        w = self.log_weight.clamp(-4, 4).exp()
        total = a + w * b
        combined = total / (-inner(total, total)).clamp_min(1e-8).sqrt()
        return self.act((2 * self.coordinate_scale * origin_log(combined)).transpose(1, 2))


class GyroFeatureNorm(nn.Module):
    """受ILNN启发的质心归一化：采用平方测地距离方差，非源码逐行复现。"""
    def __init__(self, channels):
        """同一通道向量构成一个流形点，运行统计仅由训练批更新。"""
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer('running_mean', lift(torch.zeros(1, channels)))
        self.register_buffer('running_var', torch.ones(()))
        self.register_buffer('coordinate_scale', torch.tensor(math.sqrt(channels)))

    def forward(self, x):
        """[B,C,N]映射、几何中心化、尺度归一、偏置后映回同形状。"""
        shape = x.shape
        h = origin_exp(x.transpose(1, 2).reshape(-1, shape[1]) / self.coordinate_scale)
        mean = centroid(h) if self.training else self.running_mean
        inverse = torch.cat((mean[..., :1], -mean[..., 1:]), -1)
        centered = origin_log(translate(inverse, h))
        var = centered.square().sum(-1).mean() if self.training else self.running_var
        if self.training:
            with torch.no_grad():
                mixed = .9 * self.running_mean + .1 * mean
                self.running_mean.copy_(mixed / (-inner(mixed, mixed)).sqrt())
                self.running_var.lerp_(var.detach(), .1)
        scaled = centered * (self.log_scale.clamp(-4, 4).exp() / (var + 1e-5).sqrt())
        result = origin_log(translate(origin_exp(self.bias[None]), origin_exp(scaled)))
        return (result * self.coordinate_scale).reshape(shape[0], shape[2], shape[1]).transpose(1, 2)


class ChannelReallocation(nn.Module):
    """MogaNet通道分解迁移：保留原瓶颈，增加逐点共享基底差值校准。"""
    def __init__(self, base, hidden):
        """不加入二维深度卷积，不沿无规则点索引卷积。"""
        super().__init__()
        self.net1, self.net2, self.act = base.net1, base.net2, base.act
        self.decompose = nn.Conv1d(hidden, 1, 1)
        self.sigma = nn.Parameter(torch.full((1, hidden, 1), 1e-5))

    def forward(self, x):
        """对瓶颈特征减去学习的公共分量，再执行原net2与残差。"""
        h = self.net1(x)
        h = h + self.sigma * (h - F.gelu(self.decompose(h)))
        return self.act(self.net2(h) + x)


def install_component(model, variant):
    """仅安装指定新组件，隔离初始化随机流。"""
    if variant == 'off':
        return model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(361203)
        channels = model.feature_list[-1]
        if variant == 'lres':
            model.conv_list[-1] = LorentzResidual(model.conv_list[-1], channels)
        elif variant == 'gyronorm':
            model.bn_local_list[-1] = GyroFeatureNorm(channels)
        elif variant == 'channelrealloc':
            model.conv_list[-1] = ChannelReallocation(model.conv_list[-1], channels // 2)
        else:
            raise ValueError(variant)
    return model


def component_diagnostics(model):
    """读取固定参数和已有运行统计，无额外前向。"""
    return {n: float(m.running_var) for n, m in model.named_modules() if isinstance(m, GyroFeatureNorm)}
