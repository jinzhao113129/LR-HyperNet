"""仅适配作者代码的导入接口，不实现替代神经元或下载权重。"""
from __future__ import annotations

from torch import nn
from torch.nn.init import trunc_normal_


class MultiStepLIFNode(nn.Module):
    """构造占位：作者工厂先创建LIF，再全部替换成其原版iLIF。"""

    def __init__(self, tau=2., v_threshold=1., **kwargs):
        """只保存替换工厂需要读取的阈值，不创建参数或状态。"""
        super().__init__()
        self.v_threshold = float(v_threshold)

    def forward(self, x):
        """任何未替换的占位节点均显式报错，绝不静默使用近似实现。"""
        raise RuntimeError('LIF placeholder must be replaced by official SDNA iLIF')


class MultiStepParametricLIFNode(MultiStepLIFNode):
    """仅用于作者工厂的类型判断，本次不使用PLIF模型。"""


def register_model(function):
    """保留工厂函数；不注册到全局timm表，避免污染其他准备包。"""
    return function


def to_2tuple(value):
    """兼容原始导入，不改变模型运算。"""
    return value if isinstance(value, tuple) else (value, value)


def _cfg():
    """作者赋予的default_cfg仅作元数据，本包不触发权重加载。"""
    return {}


def create_model(*args, **kwargs):
    """禁止通过兼容入口启动作者文件中的演示或其他模型。"""
    raise RuntimeError('Use sdna_branch.build_sdna_features; no pretrained entry')
