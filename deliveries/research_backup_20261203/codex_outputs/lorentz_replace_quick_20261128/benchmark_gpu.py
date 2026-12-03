"""逐个进程测试batch4/8/16，显存不足显式记录，不自动启动训练。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    """输入绝对数据/输出路径及物理GPU，输出冒烟结果和吞吐建议。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args()
    if not args.data.is_absolute() or not args.output.is_absolute():
        raise ValueError('Data/output must be absolute paths')
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    rows = []
    for batch in (4, 8, 16):
        output = args.output / f'batch{batch}.smoke.json'
        command = [sys.executable, str(root / 'run.py'), 'smoke', '--data', str(args.data),
                   '--output', str(output), '--gpu', str(args.gpu), '--batch', str(batch)]
        with (args.output / f'batch{batch}.log').open('w', encoding='utf-8') as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        record = json.loads(output.read_text(encoding='utf-8')) if output.exists() else {}
        rows.append(dict(batch=batch, accum=32 // batch, returncode=completed.returncode,
                         passed=completed.returncode == 0 and bool(record.get('passed')),
                         examples_per_second=record.get('examples_per_second'),
                         peak_reserved=record.get('peak_reserved')))
    valid = [row for row in rows if row['passed']]
    report = dict(results=rows,
                  recommended_batch=max(valid, key=lambda row: row['examples_per_second'])['batch']
                  if valid else None,
                  note='No training started. Freeze batch before comparing accuracy.')
    (args.output / 'benchmark.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not valid:
        raise SystemExit('No batch passed; inspect logs before training')


if __name__ == '__main__':
    main()
