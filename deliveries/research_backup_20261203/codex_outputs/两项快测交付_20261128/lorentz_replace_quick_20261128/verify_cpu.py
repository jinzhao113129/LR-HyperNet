"""保存CPU验收日志和结构化结果，不调用GPU或训练入口。"""
from __future__ import annotations

import io
import json
from pathlib import Path
import time
import unittest


def main() -> None:
    """运行12项新测试和20项继承回归，结果保存到准备包目录。"""
    root = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['test_lorentz', 'test_preparation', 'test_readout'])
    stream = io.StringIO()
    start = time.perf_counter()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (root / 'cpu_test.log').write_text(stream.getvalue(), encoding='utf-8')
    report = dict(passed=result.wasSuccessful(), tests_run=result.testsRun,
                  new_lorentz_tests=12, inherited_regression_tests=20,
                  failures=len(result.failures), errors=len(result.errors),
                  seconds=time.perf_counter() - start,
                  gpu_smoke='NOT RUN', training='NOT RUN')
    (root / 'cpu_test_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
