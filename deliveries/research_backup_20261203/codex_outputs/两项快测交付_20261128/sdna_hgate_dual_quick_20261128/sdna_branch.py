"""SECNet双曲门控＋作者Linear SDNA骨干；复用既有双分支融合接口。"""
from __future__ import annotations

import torch
from torch import nn

from imp_branch import event_frames
from sdna_vendor.compat import MultiStepLIFNode
from sdna_vendor.ilif import MultiStepMultiSpikeNode
from sdna_vendor.model_sdna import QKFormer_enat_localsdsa_ilif_gatefix


def build_sdna_features(tiny: bool = False) -> nn.Module:
    """无预训练创建完整SDNA特征骨干，返回[T,B,256]，小模型仅供CPU测试。"""
    model = QKFormer_enat_localsdsa_ilif_gatefix(
        pretrained=False, num_classes=0, embed_dims=32 if tiny else 256,
        depths=3 if tiny else 4, pos_mode='cpe', dilations=(3, 2),
        enat_heads=0, mlp_ratios=1, T=16, ilif_d=4,
        ilif_membrane=True, ilif_leaky=True)
    for module in model.modules():
        if isinstance(module, MultiStepLIFNode):
            raise RuntimeError('Official iLIF replacement incomplete')
        if isinstance(module, MultiStepMultiSpikeNode):
            # 原文表6的同质tau消融最优值；不是作者源码默认的2.0。
            module.tau = 1.5
    return model


class SDNAHGateDual(nn.Module):
    """两路同事件、独立投影256维后拼接，保持原逐时间步融合与监督。"""

    def __init__(self, secnet: nn.Module, sec_dim: int = 1080,
                 classes: int = 101, tiny: bool = False):
        """SECNet须在构建时启用门控；不在构建优化器后新增任何参数。"""
        super().__init__()
        if not getattr(secnet, 'use_hyperbolic_gate', False):
            raise ValueError('This delivery requires SECNet hyperbolic_gate=True')
        self.secnet = secnet
        self.secnet.classifier = nn.Identity()
        self.snn = build_sdna_features(tiny)
        self.sec_project = nn.Sequential(nn.LayerNorm(sec_dim), nn.Linear(sec_dim, 256))
        self.snn_project = nn.Sequential(nn.LayerNorm(32 if tiny else 256),
                                         nn.Linear(32 if tiny else 256, 256))
        self.fusion_head = nn.Sequential(nn.Dropout(.5), nn.Linear(512, classes))
        self.size = 16 if tiny else 128
        self.temporal_logits = None

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """[B,4,N]→16步融合→[B,101]；官方iLIF每次调用独立初始化膜电位。"""
        self.temporal_logits = None
        sec = self.sec_project(self.secnet(points))
        temporal = self.snn_project(
            self.snn.forward_features(event_frames(points, steps=16, size=self.size)))
        features = torch.cat((sec.unsqueeze(0).expand(temporal.shape[0], -1, -1),
                              temporal), dim=-1)
        self.temporal_logits = self.fusion_head(features)
        return self.temporal_logits.mean(0)
