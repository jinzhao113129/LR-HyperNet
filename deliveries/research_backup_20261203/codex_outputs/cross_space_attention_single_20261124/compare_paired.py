"""按逐样本预测计算配对收益、伤害和双侧精确McNemar检验。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def compare(first: Path, second: Path) -> dict:
    """第二臂相对第一臂；要求标签、推理种子与batch一致。"""
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        for key in ('y_true', 'seed', 'batch', 'weights', 'data_sha256'):
            if key not in a or key not in b or not np.array_equal(a[key], b[key]):
                raise ValueError('配对口径不一致或缺失：' + key)
        correct_a, correct_b = a['y_pred'] == a['y_true'], b['y_pred'] == b['y_true']
        gained = int((~correct_a & correct_b).sum())
        harmed = int((correct_a & ~correct_b).sum())
        n = gained + harmed
        pvalue = min(1., 2 * sum(math.comb(n, k) for k in range(min(gained, harmed) + 1)) / 2**n)
        return dict(records=int(correct_a.size), gained=gained, harmed=harmed,
                    first_accuracy=100 * correct_a.mean(), second_accuracy=100 * correct_b.mean(),
                    difference_pp=100 * (correct_b.mean() - correct_a.mean()),
                    mcnemar_exact_two_sided_p=pvalue, pilot_single_seed=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))
