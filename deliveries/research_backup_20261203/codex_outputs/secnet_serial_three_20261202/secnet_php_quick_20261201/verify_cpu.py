"""只运行CPU数学和真实网络回归，保存日志/报告；不启动训练CLI。"""
from __future__ import annotations

import io
import json
from pathlib import Path
import time
import unittest


def main() -> None:
    """运行三组件验收与继承回归，区分CPU通过和GPU未验收。"""
    root = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['test_components', 'test_preparation', 'test_readout'])
    stream = io.StringIO()
    start = time.perf_counter()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (root / 'cpu_test.log').write_text(stream.getvalue(), encoding='utf-8')
    report = dict(passed=result.wasSuccessful(), tests_run=result.testsRun,
                  failures=len(result.failures), errors=len(result.errors),
                  seconds=time.perf_counter() - start, gpu_smoke='NOT RUN', training='NOT RUN')
    (root / 'cpu_test_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not result.wasSuccessful():
        print(stream.getvalue())
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
