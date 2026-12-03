"""历史快测专用随机状态与早停状态检查。"""
from __future__ import annotations

import random

import numpy as np
import torch


def capture_rng() -> dict:
    """保存Python、NumPy、CPU和全部可见CUDA随机流。"""
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state: dict) -> None:
    """严格恢复随机流，缺状态或GPU数量改变时拒绝续训。"""
    if not state or set(state) != {'python', 'numpy', 'cpu', 'cuda'}:
        raise ValueError('缺少完整随机状态，不能精确续训')
    if len(state['cuda']) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError('可见GPU数量改变，拒绝声称精确恢复')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def updated_patience(best: float, count: int, metric: float) -> dict:
    """计算本轮更新后的早停计数，避免保存状态比日志落后一轮。"""
    return dict(best=max(best, metric), no_improve=0 if metric > best else count + 1)
