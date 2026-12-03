"""三个隔离包分别实跑CPU单测并保留原始日志及机器可读结果。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def verify(variant: str) -> dict:
    """每包独立解释器执行，失败返回完整日志，不写成通过。"""
    target = ROOT.parent / f'imp_{variant}_quick_20261128'
    started = time.perf_counter()
    command = [sys.executable, '-X', 'utf8', '-m', 'unittest', 'discover', '-p', 'test*.py', '-v']
    result = subprocess.run(command, cwd=target, capture_output=True, text=True, encoding='utf8')
    log = result.stdout + result.stderr
    (target / 'cpu_test.log').write_text(log, encoding='utf8')
    count = re.search(r'Ran (\d+) tests', log)
    report = dict(variant=variant, passed=result.returncode == 0, exit_code=result.returncode,
                  tests_run=int(count.group(1)) if count else None,
                  elapsed_seconds=time.perf_counter() - started, python=sys.executable,
                  command=command, gpu_smoke='pending', accuracy='pending')
    (target / 'cpu_test_results.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report), flush=True)
    if result.returncode:
        print(log[-6500:], flush=True)
    return report


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as executor:
        reports = list(executor.map(verify, ('tdm', 'fractional', 'dsmpa')))
    (ROOT / 'cpu_summary.json').write_text(json.dumps(reports, indent=2), encoding='utf8')
    raise SystemExit(0 if all(r['passed'] for r in reports) else 1)
