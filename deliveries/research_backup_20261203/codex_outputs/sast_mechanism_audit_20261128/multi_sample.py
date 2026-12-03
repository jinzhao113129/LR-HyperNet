"""多样本复核：SAST 谱排序的时间相关性、数值抖动与 float32/64 差异。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128")
sys.path.insert(0, str(ROOT))
from sast_probe import audit_case, build_centers  # noqa: E402


def main() -> None:
    rows = []
    with h5py.File(r"D:\数据集\NCaltech\data\test.h5", "r") as f:
        for idx in range(5):
            sample = np.asarray(f["data"][idx])
            centers = build_centers(sample, seed=42).numpy()
            for name, coords in [("xy", centers[:, 1:3]), ("xyt", centers[:, 0:3])]:
                r = audit_case(f"{name}_s{idx}", coords, k=20, weighted=False)
                rows.append({k: r[k] for k in (
                    "name", "zero_eigenvalues", "min_gap_first16",
                    "n_gaps_below_1e_3", "abs_v1_first",
                    "v1_order_time_rank_corr", "float32_vs_float64_perm_diff",
                    "jitter_perm_diff"
                )})
    out = Path(r"D:\UserData\Desktop\学习\进组\codex_outputs\sast_mechanism_audit_20261128\multi_sample.json")
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in ("xy", "xyt"):
        vals = [r for r in rows if r["name"].startswith(name + "_")]
        print(name, "time_corr", [round(r["v1_order_time_rank_corr"], 3) for r in vals],
              "jitter_diff", [r["jitter_perm_diff"] for r in vals],
              "f32_diff", [r["float32_vs_float64_perm_diff"] for r in vals],
              "zero", [r["zero_eigenvalues"] for r in vals],
              "min_gap", [round(r["min_gap_first16"], 4) for r in vals])


if __name__ == "__main__":
    main()
