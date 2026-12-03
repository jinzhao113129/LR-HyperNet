"""固定评估口径下的逐记录配对比较，不以日志峰值代替组件效果。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def read_predictions(path: Path) -> dict:
    """读取本项目NPZ，拒绝缺少标识、重复记录或非法预测。"""
    with np.load(path, allow_pickle=False) as source:
        required = ('y_true', 'y_pred', 'mark', 'eval_seed', 'batch')
        if any(key not in source for key in required):
            raise ValueError('缺少标签/预测/mark/seed/batch: ' + str(path))
        data = {key: np.asarray(source[key]) for key in required}
    for key in ('y_true', 'y_pred', 'mark'):
        data[key] = data[key].reshape(-1)
    count = len(data['mark'])
    if count == 0 or any(len(data[key]) != count for key in ('y_true', 'y_pred')):
        raise ValueError('长度不匹配或空结果')
    if len(np.unique(data['mark'])) != count:
        raise ValueError('重复mark：先按原始记录聚合，不把窗口当独立记录')
    for key in ('y_true', 'y_pred'):
        if not np.isin(data[key], np.arange(101)).all():
            raise ValueError('类别必须是0..100整数')
    data['eval_seed'] = int(data['eval_seed'].item())
    data['batch'] = int(data['batch'].item())
    return data


def exact_mcnemar(fixes: int, harms: int) -> float:
    """不一致对上的双侧精确二项检验，零差异时p=1。"""
    count = fixes + harms
    if count == 0:
        return 1.
    probability = sum(math.comb(count, i) for i in range(min(fixes, harms) + 1)) / 2 ** count
    return min(1., 2 * probability)


def compare(reference: dict, candidate: dict, draws: int = 10000) -> dict:
    """同序、同标签、同seed/batch配对，按记录bootstrap95%区间。"""
    if reference['eval_seed'] != candidate['eval_seed'] or reference['batch'] != candidate['batch']:
        raise ValueError('评估seed或batch不同，不能直接配对')
    if not np.array_equal(reference['mark'], candidate['mark']):
        raise ValueError('mark或顺序不同，先核对来源，不静默重排')
    if not np.array_equal(reference['y_true'], candidate['y_true']):
        raise ValueError('标签不一致')
    base = reference['y_pred'] == reference['y_true']
    trial = candidate['y_pred'] == candidate['y_true']
    difference = trial.astype(float) - base.astype(float)
    fixes = int((trial & ~base).sum())
    harms = int((base & ~trial).sum())
    rng = np.random.default_rng(20261127)
    means = []
    for start in range(0, draws, 500):
        indices = rng.integers(0, len(base), size=(min(500, draws-start), len(base)))
        means.extend(difference[indices].mean(-1).tolist())
    low, high = np.quantile(means, [.025, .975]) * 100
    return dict(records=len(base), reference_acc=float(base.mean()*100),
                candidate_acc=float(trial.mean()*100), delta_pp=float(difference.mean()*100),
                fixes=fixes, harms=harms, mcnemar_exact_p=exact_mcnemar(fixes, harms),
                paired_bootstrap95_pp=[float(low), float(high)], bootstrap_draws=draws,
                bootstrap_seed=20261127,
                interpretation='单训练种子探索性配对证据；不能代替多训练种子或保证泛化')


def main() -> None:
    """显式比较同种权重的两个结果；协议身份仍需manifest人工核对。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare(read_predictions(args.reference), read_predictions(args.candidate))
    report['inputs'] = {key: dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        for key, path in [('reference', args.reference), ('candidate', args.candidate)]}
    report['protocol_note'] = 'NPZ不能证明训练协议一致。先核对manifest；raw对raw，EMA另列；多候选比较为探索性。'
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
