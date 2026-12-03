"""记录串接原型的CPU验收，不提供训练或GPU启动功能。"""
from pathlib import Path
import hashlib
import io
import json
import time
import unittest


def main() -> None:
    """运行真实测试、保存日志及原型参数统计。"""
    root = Path(__file__).resolve().parent
    start = time.perf_counter()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName('test_serial')
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (root / 'cpu_tests.log').write_text(stream.getvalue(), encoding='utf-8')
    from serial_model import make_serial_model
    model = make_serial_model()
    report = dict(passed=result.wasSuccessful(), tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors),
        seconds=time.perf_counter()-start,
        total_parameters=sum(p.numel() for p in model.parameters()),
        stem_parameters=sum(p.numel() for p in model.embed_dim.parameters()),
        gpu='NOT RUN', training='NOT RUN', accuracy='UNKNOWN',
        full_10240_cpu='stem forward only; full network tested on small input',
        test_source_sha256=hashlib.sha256((root/'test_serial.py').read_bytes()).hexdigest())
    (root / 'cpu_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(stream.getvalue())
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
