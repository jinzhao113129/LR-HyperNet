#!/usr/bin/env bash
set -euo pipefail
: "${PYTHON:?填写之前使用的Python绝对路径}"
: "${DELIVERY:?填写之前完整交付包目录}"
: "${STAGE2_RUN:?填写提前Stage2输出目录}"
ADDON="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-${STAGE2_RUN}_readout_check_20261126}"
export CUDA_VISIBLE_DEVICES=""
"$PYTHON" "$ADDON/analyze_stage2.py" --delivery "$DELIVERY" \
 --features "$STAGE2_RUN/features" --stage1 "$STAGE2_RUN/stage1_snapshot.pth" \
 --head "$STAGE2_RUN/head/last_head.pth" --out "$OUT" \
 --expected-records 1742 --threads 4
