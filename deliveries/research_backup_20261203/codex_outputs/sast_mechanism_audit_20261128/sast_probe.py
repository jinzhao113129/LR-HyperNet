"""SAST 迁移前机制探针：只读一个 N-Caltech101 测试样本，不训练、不改包。

复现 SECNet 三级 FPS/KNN 的组中心（坐标路径），在最后一级 512 个中心上
构造 kNN 图，检查特征向量符号、重根、数值抖动和置换稳定性。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\round3\lta_trial_src")
sys.path.insert(0, str(ROOT))
from modules import furthest_point_sample, index_points, square_distance  # noqa: E402


def build_centers(sample: np.ndarray, groups=(2048, 1024, 512), k=24, seed: int | None = None) -> torch.Tensor:
    """按 LocalGrouper 的坐标路径逐级 FPS+KNN，返回最后一级中心 [S,4]。

    seed 不为 None 时固定 FPS 随机起点；SECNet 原实现每次 FPS 用 randint
    随机起点，不固定会引入额外置换差异。
    """
    if seed is not None:
        torch.manual_seed(seed)
    xytp = torch.tensor(sample[None, :, :4], dtype=torch.float32)
    for s in groups:
        fps_idx = furthest_point_sample(xytp[:, :, 0:3], s).long()
        fps_idx, _ = torch.sort(fps_idx, dim=1)
        new_xytp = index_points(xytp, fps_idx)
        dists = square_distance(new_xytp, xytp)
        idx = dists.argsort()[:, :, :k]
        idx = idx.sort(dim=-1)[0]
        grouped = index_points(xytp, idx)
        new_xytp = torch.mean(grouped, dim=2, keepdim=False)
        xytp = new_xytp
    return xytp[0]


def graph_from_centers(centers: np.ndarray, k: int = 20, weighted: bool = False) -> np.ndarray:
    """对称 kNN 图；weighted=False 为 SI-Mamba 配置的 binary 图。"""
    d = np.sqrt(((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1))
    n = d.shape[0]
    idx = np.argsort(d, axis=1)[:, 1:k + 1]
    a = np.zeros((n, n), dtype=np.float64)
    if weighted:
        sigma = np.median(d[np.arange(n)[:, None], idx])
        w = np.exp(-(d[np.arange(n)[:, None], idx] ** 2) / (2 * sigma ** 2))
        np.put_along_axis(a, idx, w, axis=1)
        a = np.maximum(a, a.T)
    else:
        np.put_along_axis(a, idx, 1.0, axis=1)
        a = ((a + a.T) > 0).astype(np.float64)
    return a


def spectral(a: np.ndarray, dtype=np.float64) -> tuple[np.ndarray, np.ndarray]:
    """论文 L_rw 的稳定等价计算：对 L_sym 做 eigh，再还原 v_rw = D^-1/2 u。

    L_rw = I - D^-1 A 非对称，不能直接 eigh；L_sym = I - D^-1/2 A D^-1/2
    与 L_rw 相似、特征值相同，eigh 数值稳定；两者特征向量关系为
    u = D^1/2 v_rw，因此 v_rw = D^-1/2 u。
    """
    deg = a.sum(1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    lap_sym = np.eye(a.shape[0], dtype=dtype) - (
        inv_sqrt[:, None] * a.astype(dtype) * inv_sqrt[None, :]
    )
    ev, u = np.linalg.eigh(lap_sym)
    order = np.argsort(ev)
    ev = ev[order]
    u = u[:, order]
    vec = u * inv_sqrt[:, None]
    vec = vec / np.maximum(np.linalg.norm(vec, axis=0, keepdims=True), 1e-12)
    return ev, vec


def canonical_sign(vec: np.ndarray) -> np.ndarray:
    """论文的符号规范：首元素为负则翻转；首元素近零时记录为不稳定。"""
    out = vec.copy()
    if out[0] < 0:
        out = -out
    return out


def rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩，处理并列。"""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    # 简单并列平均
    for value in np.unique(x):
        positions = np.flatnonzero(x == value)
        if len(positions) > 1:
            ranks[positions] = ranks[positions].mean()
    return ranks


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """皮尔逊相关。"""
    return float(np.corrcoef(a, b)[0, 1])


def permutation(vec: np.ndarray) -> np.ndarray:
    """按特征向量升序得到节点顺序。"""
    return np.argsort(canonical_sign(vec), kind="stable")


def first_nonconstant(ev: np.ndarray, tol: float = 1e-8) -> int:
    """返回第一个非零特征值下标（跳过常数/零模态）。"""
    idx = np.flatnonzero(ev > tol)
    return int(idx[0]) if len(idx) else 0


def audit_case(name: str, centers: np.ndarray, k: int, weighted: bool) -> dict:
    """单个建图口径的稳定性审计。"""
    a = graph_from_centers(centers, k=k, weighted=weighted)
    ev, vec = spectral(a, np.float64)
    zeros = int((ev < 1e-8).sum())
    gaps = np.diff(ev[:16])
    k0 = first_nonconstant(ev)
    v1 = canonical_sign(vec[:, k0])
    v2 = canonical_sign(vec[:, k0 + 1])
    v3 = canonical_sign(vec[:, k0 + 2])
    p1 = permutation(vec[:, k0])
    p2 = permutation(vec[:, k0 + 1])
    p3 = permutation(vec[:, k0 + 2])
    time_corr = pearson(rankdata(p1.astype(float)), np.arange(len(p1), dtype=float))
    # float32 与 float64 的置换差异
    ev32, vec32 = spectral(a, np.float32)
    p32 = permutation(vec32[:, first_nonconstant(ev32)].astype(np.float64))
    n_diff = int((p1 != p32).sum())
    flip_match = bool(np.array_equal(p1, p32[::-1]))
    # 坐标微抖动 1e-4（模拟数值/采样噪声）后的置换变化
    rng = np.random.default_rng(42)
    jitter = centers * (1.0 + 1e-4 * rng.standard_normal(centers.shape))
    a_j = graph_from_centers(jitter, k=k, weighted=weighted)
    ev_j, vec_j = spectral(a_j, np.float64)
    p_j = permutation(vec_j[:, first_nonconstant(ev_j)])
    n_jitter = int((p1 != p_j).sum())
    # 图连通分量（0 特征值个数已近似）
    return dict(
        name=name, k=k, weighted=weighted, nodes=int(len(centers)),
        zero_eigenvalues=zeros,
        first16_eigenvalues=[float(x) for x in ev[:16]],
        min_gap_first16=float(gaps.min()) if len(gaps) else None,
        n_gaps_below_1e_3=int((gaps < 1e-3).sum()) if len(gaps) else 0,
        first_nonconstant_index=k0,
        abs_v1_first=float(abs(vec[0, k0])),
        abs_v2_first=float(abs(vec[0, k0 + 1])),
        v1_order_time_rank_corr=time_corr,
        v1_permutation_first20=[int(x) for x in p1[:20]],
        v2_permutation_first20=[int(x) for x in p2[:20]],
        v3_permutation_first20=[int(x) for x in p3[:20]],
        float32_vs_float64_perm_diff=n_diff,
        float32_equals_reverse=flip_match,
        jitter_perm_diff=n_jitter,
        v1_values_first20=[float(x) for x in v1[:20]],
        v2_values_first20=[float(x) for x in v2[:20]],
    )


def main() -> None:
    data_path = Path(r"D:\数据集\NCaltech\data\test.h5")
    out_dir = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128")
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(data_path, "r") as f:
        sample = np.asarray(f["data"][0])
    centers = build_centers(sample, seed=42).numpy()
    np.save(out_dir / "stage3_centers_sample0.npy", centers)
    cases = []
    for name, coords in [
        ("xy_binary", centers[:, 1:3]),
        ("xyt_binary", centers[:, 0:3]),
        ("xyt_binary_time2", centers[:, 0:3] * np.array([2.0, 1.0, 1.0])),
        ("xyt_binary_time0.5", centers[:, 0:3] * np.array([0.5, 1.0, 1.0])),
        ("xyt_gaussian", centers[:, 0:3]),
    ]:
        cases.append(audit_case(name, coords, k=20, weighted=(name == "xyt_gaussian")))
    result = dict(sample="test.h5[0]", centers_shape=list(centers.shape),
                  center_ranges={str(i): [float(centers[:, i].min()), float(centers[:, i].max())]
                                 for i in range(4)}, cases=cases)
    (out_dir / "audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
