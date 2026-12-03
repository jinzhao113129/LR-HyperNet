"""从冻结IMP包生成三个隔离快测副本；不启动GPU任务。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'friend_quick_tests_20261126/02_secnet_imp_dual'


def prepare(variant: str) -> Path:
    """复制完整运行环境入口，新增一个冻结组件，保留旧包。"""
    target = ROOT.parent / f'imp_{variant}_quick_20261128'
    if target.exists():
        raise FileExistsError(str(target))
    shutil.copytree(BASE, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('components.py', 'test_components.py'):
        shutil.copy2(ROOT / name, target / name)
    shutil.copytree(ROOT / 'reference', target / 'reference', dirs_exist_ok=True)
    run = (target / 'run.py').read_text(encoding='utf8')
    run = run.replace('def make_model(job: str, tiny: bool = False):',
                      'def _make_base_model(job: str, tiny: bool = False):')
    insertion = '''def make_model(job: str, tiny: bool = False):
    """新组件共享完整IMP初值，随后只接入一个冻结因素。"""
    if job in ('tdm', 'fractional', 'dsmpa'):
        import torch
        from components import configure
        model = _make_base_model('dual', tiny)
        with torch.random.fork_rng(devices=[]):
            return configure(model, job)
    return _make_base_model(job, tiny)


'''
    run = run.replace('def make_optimizer(model, job: str):', insertion + 'def make_optimizer(model, job: str):')
    run = run.replace("if config['job'] == 'dual':", "if config['job'] in ('dual', 'tdm', 'fractional', 'dsmpa'):")
    run = run.replace("    write_json(args.output, dict(passed=bool(passed)", '''    if config['job'] in ('tdm', 'dsmpa'):
        token = '.tdm.' if config['job'] == 'tdm' else '.attentions.'
        passed &= all(any(token in name and value > 0
                          for name, value in row['gradients'].items()) for row in rows)
    write_json(args.output, dict(passed=bool(passed)''')
    run = run.replace('朋友机器独立快测入口', '独立IMP组件快测入口')
    run = run.replace('            if value.is_floating_point():',
                      "            if name.endswith('.alpha'):\n                target.copy_(value)\n            elif value.is_floating_point():")
    (target / 'run.py').write_text(run, encoding='utf8', newline='\n')
    title = {'tdm': 'IMP双分支＋时间差分调制', 'fractional': 'IMP双分支分数阶充电适配',
             'dsmpa': 'IMP双分支＋膜电位脉冲注意力'}[variant]
    (target / 'job.json').write_text(json.dumps(dict(job=variant, title=title), ensure_ascii=False, indent=2), encoding='utf8')
    return target


def manifest(target: Path) -> None:
    """散列代码、测试、启动器、配置和原始参考，不散列递归清单自身。"""
    files = [p for p in target.rglob('*') if p.is_file() and
             p.suffix in ('.py', '.sh', '.json') and '__pycache__' not in p.parts and
             p.name not in ('source_manifest.json', 'cpu_test_results.json')]
    result = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(files)}
    (target / 'source_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    for name in ('tdm', 'fractional', 'dsmpa'):
        output = prepare(name)
        manifest(output)
        print(output)
