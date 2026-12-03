"""受DeepLA-Net监督思路启发的分类辅助头，不复现完整HDS。"""
from torch import nn


def enable_auxiliary(model):
    """在原模型构建后注册两头，不影响原骨干初始化与测试路径。"""
    model.aux_heads = nn.ModuleList([
        nn.Linear(model.feature_list[i + 1], 101) for i in range(2)])
    model.auxiliary_logits = None
    return model
