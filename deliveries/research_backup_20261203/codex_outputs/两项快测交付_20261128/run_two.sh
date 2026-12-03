#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${1:?absolute python path}"
DATA="${2:?absolute lightweight H5 directory}"
OUT="${3:?new absolute output root}"
GPU_A="${4:?physical GPU for SDNA dual}"
GPU_B="${5:?different physical GPU for Lorentz replacement}"
if [[ "$PY" != /* || "$DATA" != /* || "$OUT" != /* ]]; then
  echo 'PY, DATA, OUT must be absolute paths'
  exit 2
fi
if [[ ! "$GPU_A" =~ ^[0-9]+$ || ! "$GPU_B" =~ ^[0-9]+$ ]]; then
  echo 'Use two different physical integer GPU indices'
  exit 2
fi
GPU_A=$((10#$GPU_A))
GPU_B=$((10#$GPU_B))
if [[ "$GPU_A" == "$GPU_B" ]]; then
  echo 'Two tasks cannot use the same physical GPU'
  exit 2
fi
if [[ ! -x "$PY" || ! -f "$DATA/train.h5" || ! -f "$DATA/test.h5" ]]; then
  echo 'Python or lightweight H5 files missing'
  exit 2
fi
if [[ -e "$OUT" ]]; then
  echo 'Output root already exists; use a new path'
  exit 2
fi
mkdir -p "$OUT"
nohup bash "$ROOT/sdna_hgate_dual_quick_20261128/start.sh" "$DATA" "$OUT/01_sdna_hgate" "$GPU_A" "$PY" 8 > "$OUT/01_sdna_hgate.console.log" 2>&1 &
PID_A=$!
echo "$PID_A" > "$OUT/01_sdna_hgate.pid"
nohup bash "$ROOT/lorentz_replace_quick_20261128/start.sh" "$DATA" "$OUT/02_lorentz_replace" "$GPU_B" "$PY" 8 > "$OUT/02_lorentz_replace.console.log" 2>&1 &
PID_B=$!
echo "$PID_B" > "$OUT/02_lorentz_replace.pid"
echo "SDNA dual PID=$PID_A physical GPU=$GPU_A log=$OUT/01_sdna_hgate.console.log"
echo "Lorentz replacement PID=$PID_B physical GPU=$GPU_B log=$OUT/02_lorentz_replace.console.log"
echo 'Each task checks data and GPU smoke before training; inspect both logs.'
