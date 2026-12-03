#!/usr/bin/env bash
# 显式执行才启动；先冒烟、等待真实释放，再起单组件训练。
set -euo pipefail
: "${CACHE_ROOT:?请指定完整特征缓存目录}"
: "${RUN_ROOT:?请指定新的训练输出目录}"
PYTHON_BIN="${PYTHON_BIN:-/home/zhaojin/venv/bin/python}"
export CUDA_VISIBLE_DEVICES=0
PACKET_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SMOKE_RESULT="${RUN_ROOT}.smoke_b8.json"
if [[ -e "$RUN_ROOT" || -e "$SMOKE_RESULT" ]]; then
  echo '输出已存在，不覆盖、不自动续训' >&2
  exit 1
fi
mkdir -p -- "$(dirname -- "$RUN_ROOT")"
"$PYTHON_BIN" "$PACKET_ROOT/wait_gpu_idle.py" --timeout 120
"$PYTHON_BIN" "$PACKET_ROOT/smoke_gpu.py" --cache "$CACHE_ROOT" --batch 8 --output "$SMOKE_RESULT"
"$PYTHON_BIN" "$PACKET_ROOT/wait_gpu_idle.py" --timeout 120
"$PYTHON_BIN" "$PACKET_ROOT/run_quick.py" --cache "$CACHE_ROOT" --output "$RUN_ROOT" --smoke-result "$SMOKE_RESULT" --execute
