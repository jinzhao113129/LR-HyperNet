"""FPS 随机起点敏感性：同一测试样本、不同 FPS 种子对谱序的影响。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128")
sys.path.insert(0, str(ROOT))
from sast_probe import build_centers, permutation, spectral, graph_from_centers, canonical_sign, rankdata  # noqa: E402


def main() -> None:
    with h5py.File(r"D:\数据集\NCaltech\data\test.h5", "r") as f:
        sample = np.asarray(f["data"][0])
    rows = []
    base = None
    for seed in (42, 43, 44, 45, 46):
        centers = build_centers(sample, seed=seed).numpy()[:, 0:3]
        ev, vec = spectral(graph_from_centers(centers, 20, False), np.float64)
        k0 = int(np.flatnonzero(ev > 1e-8)[0])
        p = permutation(vec[:, k0])
        corr = float(np.corrcoef(rankdata(p.astype(float)), np.arange(len(p), dtype=float))[0, 1])
        if base is None:
            base = p
        rows.append(dict(seed=seed, time_rank_corr=corr,
                         perm_diff_vs_seed42=int((p != base).sum()),
                         center_t_min=float(centers[:, 0].min()),
                         center_t_max=float(centers[:, 0].max())))
    out = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128\fps_seed_sensitivity.json")
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
