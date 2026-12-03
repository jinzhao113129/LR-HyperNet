"""相邻步蒸馏适配：后一步教师detach，不改膜电位或推理。"""
import torch
from torch.nn import functional as F


def guidance_loss(logits: torch.Tensor, temperature: float = 2.,
                  discard_probability: float = .5) -> torch.Tensor:
    """输入[T,B,C]，保留最大相邻KL，其他随机丢弃后归一化平均。"""
    if logits.ndim != 3 or logits.shape[0] < 2 or temperature <= 0:
        raise ValueError('需要至少两步logits及正温度')
    if not 0 <= discard_probability <= 1:
        raise ValueError('丢弃概率超范围')
    student = (logits[:-1] / temperature).log_softmax(-1)
    teacher = (logits[1:].detach() / temperature).softmax(-1)
    losses = F.kl_div(student, teacher, reduction='none').sum(-1).mean(-1)
    losses = losses * temperature ** 2
    keep = torch.rand_like(losses) >= discard_probability
    keep[losses.detach().argmax()] = True
    return losses[keep].mean()
