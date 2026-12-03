"""只读已导出的中心，以CPU独立检查谱排序；不导入模型或改历史结果。"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def graph(coords):
    """构造20近邻并集无向二值图，显式排除自身。"""
    dist = np.sum((coords[:, None] - coords[None, :]) ** 2, axis=-1)
    np.fill_diagonal(dist, np.inf)
    idx = np.argsort(dist, axis=1, kind="stable")[:, :20]
    a = np.zeros(dist.shape, dtype=np.float64)
    np.put_along_axis(a, idx, 1.0, axis=1)
    return np.maximum(a, a.T)


def solve(a, dtype=np.float64):
    """在指定精度下计算对称谱，再还原随机游走特征向量。"""
    a = a.astype(dtype)
    inv = np.reciprocal(np.sqrt(a.sum(axis=1)))
    lap = np.eye(len(a), dtype=dtype) - inv[:, None] * a * inv[None, :]
    val, u = np.linalg.eigh(lap)
    k = int(np.flatnonzero(val > (1e-5 if dtype == np.float32 else 1e-8))[0])
    v = inv * u[:, k]
    anchor = int(np.argmax(np.abs(v)))
    v *= 1 if v[anchor] >= 0 else -1
    return val, v, lap.dtype.name


def ranks(values):
    """计算含并列平均值的秩。"""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    return (start + (counts - 1) / 2)[inverse]


def compare(p, q):
    """报告反序等价下的秩位移和Kendall逆序比例，避免只数位置不等。"""
    n = len(p)
    rp = np.argsort(p)
    choices = []
    for order in (q, q[::-1]):
        rq = np.argsort(order)
        sequence = rq[p]
        inversion = np.count_nonzero(np.triu(sequence[:, None] > sequence[None, :], 1))
        choices.append(dict(
            differing_positions=int(np.sum(p != order)),
            mean_rank_displacement=float(np.abs(rp - rq).mean() / (n - 1)),
            kendall_discordance=float(inversion / (n * (n - 1) / 2)),
        ))
    return min(choices, key=lambda row: row['kendall_discordance'])


def main():
    """读取样本0既有中心，输出独立文件，保留原JSON。"""
    c = np.load(ROOT / 'stage3_centers_sample0.npy').astype(np.float64)
    permutations, rows = {}, []
    for scale in (0.5, 1., 2.):
        a = graph(c[:, :3] * [scale, 1., 1.])
        val, v, dtype = solve(a)
        p = np.argsort(v, kind='stable')
        permutations[scale] = p
        val32, v32, dtype32 = solve(a, np.float32)
        jitter = c[:, :3] * [scale, 1., 1.]
        jitter *= 1 + 1e-4 * np.random.default_rng(42).standard_normal(jitter.shape)
        _, vj, _ = solve(graph(jitter))
        rows.append(dict(scale=scale, eigenvalues=val[:4].tolist(),
            abs_spearman_actual_time=float(abs(np.corrcoef(ranks(v), ranks(c[:, 0]))[0, 1])),
            float64_dtype=dtype, float32_dtype=dtype32,
            float32_vs_float64=compare(p, np.argsort(v32, kind='stable')),
            jitter=compare(p, np.argsort(vj, kind='stable'))))
    for row in rows:
        row['scale_vs_1'] = compare(permutations[1.], permutations[row['scale']])
    a = graph(c[:, :3])
    rw = np.eye(len(a)) - a / a.sum(1)[:, None]
    bad = np.linalg.eigvalsh(rw)
    n = len(a)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 3))
    weight = rng.normal(size=(n // 2 + 1, 3)) + 1j * rng.normal(size=(n // 2 + 1, 3))
    def filt(z):
        return np.fft.irfft(np.fft.rfft(z, axis=0) * weight, n=n, axis=0)
    p = rng.permutation(n)
    def replay(z):
        return filt(z[p])[np.argsort(p)]
    z = rng.normal(size=x.shape)
    identity_error = float(np.max(np.abs(replay(x + z) - replay(x) - replay(z))))
    result = dict(scope='saved sample0 centers only; not a five-record replication',
        scales=rows, wrong_eigh_min_eigenvalues=bad[:3].tolist(),
        conjugated_fft_linearity_error=identity_error,
        note='No trained model logits or accuracy evaluated. Sign-aligned metrics treat reversal as equivalent for order stability only.')
    (ROOT / 'independent_review_probe_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
