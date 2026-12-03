"""仅等待GPU0实际空闲，避免五步冒烟退出后的利用率残留误判。"""
from __future__ import annotations

import argparse
import time

from gpu_runtime import inventory


def main() -> None:
    """两次确认无计算进程、低显存和低利用率；超时退出，不终止进程。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    start, consecutive = time.monotonic(), 0
    while time.monotonic() - start < args.timeout:
        gpu = next(row for row in inventory() if row['index'] == 0)
        free = not gpu['compute_busy'] and gpu['memory_used_mib'] <= 1024 and gpu['utilization'] <= 5
        consecutive = consecutive + 1 if free else 0
        if consecutive >= 2:
            return
        time.sleep(5)
    raise SystemExit('GPU0未实际空闲，未启动后续步骤')


if __name__ == '__main__':
    main()
