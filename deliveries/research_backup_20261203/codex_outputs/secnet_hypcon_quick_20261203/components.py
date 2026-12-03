"""第七批：RBF分类、双曲双视图训练、跨通道注意力，彼此独立。"""
import torch
from torch import nn
from torch.nn import functional as F
from kac_head import RBFClassifier
from hyperbolic_contrastive import HyperbolicSupCon


class TwoViewTraining(nn.Module):
    """训练用两次随机失活的同输入编码；推理仅执行一次编码。"""
    def __init__(self, model):
        """沿用原分类头；双曲投影仅训练时使用。"""
        super().__init__()
        self.head = model.classifier[-1]
        model.classifier[-1] = nn.Identity()
        self.encoder = model
        self.projection = nn.Linear(self.head.in_features, 64)
        self.contrastive = HyperbolicSupCon()
        self.features = None

    def forward(self, x):
        """两个视图来自现有dropout及FPS随机性，无新事件裁剪。"""
        first = self.encoder(x)
        logits = self.head(first)
        if self.training:
            second = self.encoder(x)
            self.features = torch.stack((self.projection(first), self.projection(second)), 1)
            logits = (logits + self.head(second)) / 2
        else:
            self.features = None
        return logits

    def auxiliary_loss(self, labels):
        """固定权重0.1，标签仅训练使用；评估不构造对比损失。"""
        return .1 * self.contrastive(self.features, labels) if self.training else 0


class ChannelAttention(nn.Module):
    """XCiT启发的通道间注意力，不构建中心点之间的N×N矩阵。"""
    def __init__(self, channels, heads=4):
        """通道540可分4头，每头135维；固定残差系数0.1。"""
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3*channels)
        self.output = nn.Linear(channels, channels)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))

    def forward(self, x):
        """[B,C,N]→同形；Q/K沿中心维归一，softmax沿通道维。"""
        z = x.transpose(1, 2)
        b, n, c = z.shape
        q, k, v = self.qkv(self.norm(z)).reshape(b,n,3,self.heads,c//self.heads).permute(2,0,3,4,1)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-1,-2)) * self.temperature).softmax(-1)
        result = (attn @ v).permute(0,3,1,2).reshape(b,n,c)
        return (z + .1*self.output(result)).transpose(1,2)


def install_component(model, variant):
    """隔离初始化随机流，不同时安装多项。"""
    if variant == 'off':
        return model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(371203)
        if variant == 'kac':
            layer=model.classifier[-1]
            model.classifier[-1]=RBFClassifier(layer.in_features,layer.out_features)
        elif variant == 'hypcon':
            model=TwoViewTraining(model)
        elif variant == 'xca':
            # 与原局部门控分支串接；只引入通道交互，不更改分组。
            model.conv_list[-1]=nn.Sequential(model.conv_list[-1],ChannelAttention(model.feature_list[-1]))
        else:
            raise ValueError(variant)
    return model


def component_diagnostics(model):
    """当前仅记录对比损失的固定尺度，不额外前向。"""
    return {'contrastive_weight':.1} if isinstance(model,TwoViewTraining) else {}
