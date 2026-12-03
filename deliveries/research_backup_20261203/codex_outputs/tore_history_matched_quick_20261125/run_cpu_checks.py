"""本地CPU语法及测试入口，保存真实测试结果，不占GPU。"""
from __future__ import annotations

import json
from pathlib import Path
import py_compile
import sys
import time
import unittest


def main() -> None:
    """编译独立包并执行CPU测试，结果与日志写入本包。"""
    root = Path(__file__).resolve().parent
    start = time.perf_counter()
    files = list(root.rglob('*.py'))
    for path in files:
        py_compile.compile(str(path), doraise=True)
    suite = unittest.defaultTestLoader.discover(str(root), pattern='test_*.py')
    with (root / 'cpu_test.log').open('w', encoding='utf-8') as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    report = dict(py_compile_files=len(files), tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        passed=result.wasSuccessful(), seconds=time.perf_counter() - start,
        gpu_test='not_run', real_feature_export='see_cache_manifest_and_acceptance_report')
    (root / 'test_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    main()
