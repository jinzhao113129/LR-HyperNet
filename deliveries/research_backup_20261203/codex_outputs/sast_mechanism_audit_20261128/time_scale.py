"""时间尺度敏感性：同一批中心，t 权重 0.5/1/2 的谱序差异。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128")
sys.path.insert(0, str(ROOT))
from sast_probe import audit_case, build_centers, permutation, spectral, graph_from_centers  # noqa: E402


def main() -> None:
    rows = []
    with h5py.File(r"D:\数据集\NCaltech\data\test.h5", "r") as f:
        for idx in range(5):
            centers = build_centers(np.asarray(f["data"][idx]), seed=42).numpy()[:, 0:3]
            perms = {}
            for scale in (0.5, 1.0, 2.0):
                coords = centers * np.array([scale, 1.0, 1.0])
                perms[scale] = permutation(spectral(graph_from_centers(coords, 20, False))[1][:, 0])
            for scale in (0.5, 1.0, 2.0):
                coords = centers * np.array([scale, 1.0, 1.0])
                rows.append(dict(sample=idx, t_scale=scale,
                                 time_rank_corr=audit_case("tmp", coords, 20, False)["v1_order_time_rank_corr"],
                                 perm_diff_vs_scale1=int((perms[scale] != perms[1.0]).sum())))
    out = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128\time_scale.json")
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for scale in (0.5, 1.0, 2.0):
        vals = [r for r in rows if r["t_scale"] == scale]
        print("scale", scale, "corr", [round(r["time_rank_corr"], 3) for r in vals],
              "perm_diff_vs_1", [r["perm_diff_vs_scale1"] for r in vals])


if __name__ == "__main__":
    main()
