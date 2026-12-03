#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
DATA="${1:?lightweight data directory}"
OUT="${2:?new absolute output directory}"
GPU="${3:?physical GPU index}"
PY="${4:-python}"
BATCH="${5:-8}"
if [[ "$DATA" != /* || "$OUT" != /* ]]; then echo 'DATA and OUT must be absolute paths'; exit 2; fi
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1
"$PY" run.py check --data "$DATA" --output "$OUT" --batch "$BATCH"
"$PY" run.py smoke --data "$DATA" --gpu "$GPU" --batch "$BATCH" --output "$OUT.smoke.json"
"$PY" run.py train --data "$DATA" --gpu "$GPU" --batch "$BATCH" --output "$OUT" --smoke "$OUT.smoke.json"
