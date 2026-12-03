"""本实验包的Stage-2严格骨干恢复，不修改原Stage-2源码。"""
from pathlib import Path
import sys

import torch

from launch_common import BUNDLE

for directory in (BUNDLE, BUNDLE/'models', BUNDLE/'tools'):
    sys.path.insert(0, str(directory))
from extract_preds import build_model


def load_backbone(checkpoint_path: str, num_classes: int = 101):
    """仅接受带args的自训raw checkpoint，严格恢复全部组件并冻结骨干。"""
    checkpoint = torch.load(Path(checkpoint_path), map_location='cpu', weights_only=False)
    saved = checkpoint.get('args')
    if not isinstance(saved, dict) or not isinstance(checkpoint.get('net'), dict):
        raise ValueError('需要本轮自训net+args，不猜测历史组件结构')
    if int(saved.get('num_category', num_classes)) != num_classes:
        raise ValueError('checkpoint类别数与Stage-2不一致')
    if saved.get('remote_g16') and saved.get('g16_treatment') != 'cosine_near':
        raise ValueError('本组合包只接受cosine_near G16，不猜测其他treatment')
    model, _ = build_model(dict(saved), num_classes)
    state = checkpoint['net']
    if state and all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model
