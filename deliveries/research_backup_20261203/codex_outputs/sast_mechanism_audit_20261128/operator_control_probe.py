"""CPU算子控制实验；合成特征与权重只用于验证数学性质，不代表模型效果。"""
import json
from pathlib import Path
import numpy as np
from independent_review_probe import graph, solve

ROOT = Path(__file__).resolve().parent


def relative(a, b):
    """计算相对L2差异。"""
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def mapped_vector(a, wrong=False):
    """提取正确首非零向量，或错误eigh路径的最小向量。"""
    if not wrong:
        return solve(a)[1]
    rw = np.eye(len(a)) - a / a.sum(1)[:, None]
    return np.linalg.eigh(rw)[1][:, 0]


def main():
    """用保存中心检查谱残差、重编号等变和FFT控制组。"""
    c = np.load(ROOT / 'stage3_centers_sample0.npy').astype(np.float64)
    a = graph(c[:, :3])
    rng = np.random.default_rng(42)
    n = len(a)
    perm = rng.permutation(n)
    inverse = np.argsort(perm)
    rw = np.eye(n) - a / a.sum(1)[:, None]
    metrics = {}
    for name, wrong in [('correct', False), ('wrong_eigh', True)]:
        v = mapped_vector(a, wrong)
        v /= np.linalg.norm(v)
        mapped = mapped_vector(a[perm][:, perm], wrong)[inverse]
        mapped /= np.linalg.norm(mapped)
        lam = float(v @ rw @ v)
        metrics[name] = dict(
            eigen_residual=float(np.linalg.norm(rw @ v - lam * v)),
            reindex_abs_cosine=float(abs(v @ mapped)),
            reindex_vector_error=float(min(np.linalg.norm(v - mapped), np.linalg.norm(v + mapped))))
    # 显式定义对照：同一合成输入、同一滤波器，仅替换排序。
    x = rng.normal(size=(n, 4))
    v = mapped_vector(a)
    p = np.argsort(v, kind='stable')
    jitter = c[:, :3] * (1 + 1e-4 * rng.standard_normal((n, 3)))
    vj = mapped_vector(graph(jitter))
    if v @ vj < 0:
        vj = -vj
    orders = dict(identity=np.arange(n), reverse=np.arange(n)[::-1],
                  random=rng.permutation(n), fiedler=p,
                  fiedler_reverse=p[::-1], jitter_fiedler=np.argsort(vj, kind='stable'))
    complex_w = rng.normal(size=(n // 2 + 1, 4)) + 1j * rng.normal(size=(n // 2 + 1, 4))
    weights = dict(identity=np.ones_like(complex_w), real=complex_w.real, complex=complex_w)
    outputs = {}
    for name, w in weights.items():
        def replay(order):
            y = np.fft.irfft(np.fft.rfft(x[order], axis=0) * w, n=n, axis=0)
            return y[np.argsort(order)]
        ys = {key: replay(order) for key, order in orders.items()}
        outputs[name] = dict(
            reverse_vs_identity=relative(ys['reverse'], ys['identity']),
            random_vs_identity=relative(ys['random'], ys['identity']),
            fiedler_vs_identity=relative(ys['fiedler'], ys['identity']),
            fiedler_reverse_vs_fiedler=relative(ys['fiedler_reverse'], ys['fiedler']),
            jitter_vs_fiedler=relative(ys['jitter_fiedler'], ys['fiedler']))
    result = dict(scope='one saved center set; synthetic features and filters, no checkpoint',
                  spectral=metrics, synthetic_fft=outputs,
                  warning='Output differences alone do not establish useful geometry, stability of learned weights, or accuracy gains.')
    (ROOT / 'operator_control_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
