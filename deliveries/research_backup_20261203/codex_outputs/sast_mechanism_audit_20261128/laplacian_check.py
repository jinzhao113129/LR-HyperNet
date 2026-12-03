"""核对 SAST 论文的 Random Walk Laplacian 与官方 eigh 用法。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128")
sys.path.insert(0, str(ROOT))
from sast_probe import build_centers, graph_from_centers  # noqa: E402


def main() -> None:
    import h5py
    with h5py.File(r"D:\数据集\NCaltech\data\test.h5", "r") as f:
        sample = np.asarray(f["data"][0])
    centers = build_centers(sample, seed=42).numpy()[:, 0:3]
    a = graph_from_centers(centers, k=20, weighted=False)
    deg = a.sum(1)
    d_inv = 1.0 / np.maximum(deg, 1e-12)
    l_rw = np.eye(len(a)) - d_inv[:, None] * a
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    l_sym = np.eye(len(a)) - (d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :])
    # 正确：L_sym 用 eigh；L_rw 用 eig（非对称）
    ev_sym, vec_sym = np.linalg.eigh(l_sym)
    ev_rw, vec_rw = np.linalg.eig(l_rw)
    ev_rw = np.real(ev_rw)
    order = np.argsort(ev_rw)
    ev_rw = ev_rw[order]
    vec_rw = np.real(vec_rw[:, order])
    # 官方代码：对 L_rw 用 eigh（只读下三角，非对称矩阵）
    ev_bad, vec_bad = np.linalg.eigh(l_rw)
    # torch 同样
    ev_t_bad, _ = torch.linalg.eigh(torch.tensor(l_rw, dtype=torch.float64))
    # 比较 L_sym 与 L_rw 的特征值、特征向量（u = D^1/2 v_rw）
    u_rw = np.sqrt(deg)[:, None] * vec_rw
    # 对齐前 6 个非零模态，计算 |cos|
    vals = []
    for k in range(1, 7):
        a1 = vec_sym[:, k]
        a2 = u_rw[:, k]
        a1 = a1 / np.linalg.norm(a1)
        a2 = a2 / np.linalg.norm(a2)
        vals.append(abs(float(np.dot(a1, a2))))
    out = dict(
        eigenvalues_sym=[float(x) for x in ev_sym[:10]],
        eigenvalues_rw_eig=[float(x) for x in ev_rw[:10]],
        eigenvalues_eigh_on_rw=[float(x) for x in ev_bad[:10]],
        torch_eigh_on_rw=[float(x) for x in ev_t_bad[:10]],
        sym_min_gap_first8=float(np.diff(ev_sym[:9]).min()),
        rw_min_gap_first8=float(np.diff(ev_rw[:9]).min()),
        sym_vs_rw_eigenvector_abs_cos_first6=vals,
        zero_sym=int((ev_sym < 1e-8).sum()),
        zero_rw=int((ev_rw < 1e-8).sum()),
    )
    (ROOT / "laplacian_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
