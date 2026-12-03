#!/usr/bin/env bash
set -euo pipefail
: "${PYTHON:?设置Python绝对路径}"
: "${DELIVERY:?设置原交付目录}"
: "${DATA:?设置全量H5目录}"
: "${BEST:?设置已保存best路径}"
: "${OUT:?设置新输出目录}"
: "${CUDA_VISIBLE_DEVICES:?设置获准空闲GPU}"
ADDON="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPECTED_EPOCH="${EXPECTED_EPOCH:-36}"
"$PYTHON" "$ADDON/early_stage2.py" smoke --delivery "$DELIVERY" --data "$DATA" --stage1 "$BEST" --expected-epoch "$EXPECTED_EPOCH" --out "${OUT}_smoke"
"$PYTHON" "$ADDON/early_stage2.py" extract --delivery "$DELIVERY" --data "$DATA" --stage1 "${OUT}_smoke/stage1_snapshot.pth" --expected-epoch "$EXPECTED_EPOCH" --batch 4 --out "$OUT"
"$PYTHON" "$ADDON/early_stage2.py" train --delivery "$DELIVERY" --features "$OUT/features" --out "$OUT/head"
"$PYTHON" "$ADDON/early_stage2.py" evaluate --delivery "$DELIVERY" --features "$OUT/features" --head "$OUT/head/last_head.pth" --out "$OUT/evaluation"
