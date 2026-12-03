"""完成独立包校验和压缩；不连接服务器，不启动训练。"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from prepare_packages import BASE, ROOT, manifest


def digest(path: Path) -> str:
    """计算交付文件校验和。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(variant: str) -> dict:
    """确认测试、共享代码、语法和源码身份，再生成ZIP及SHA。"""
    target = ROOT.parent / f'imp_{variant}_quick_20261128'
    shutil.copy2(ROOT / 'reference/fractional/LICENSE', target / 'reference/fractional/LICENSE')
    tests = json.loads((target / 'cpu_test_results.json').read_text(encoding='utf8'))
    if not tests['passed'] or tests['tests_run'] != 30:
        raise RuntimeError('CPU tests not passed: ' + variant)
    shared = [p for p in BASE.rglob('*.py') if '__pycache__' not in p.parts and
              p.name not in ('run.py',)]
    for path in shared:
        if digest(path) != digest(target / path.relative_to(BASE)):
            raise RuntimeError('Unexpected baseline modification: ' + str(path))
    files = [p for p in target.rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.suffix != '.pyc']
    syntax = [p for p in files if p.suffix == '.py']
    for path in syntax:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    manifest(target)
    archive = target.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(files):
            stream.write(path, target.name + '/' + path.relative_to(target).as_posix())
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise RuntimeError('ZIP CRC failed')
        sources = json.loads((target / 'source_manifest.json').read_text(encoding='utf8'))
        for name, expected in sources.items():
            actual = hashlib.sha256(stream.read(target.name + '/' + name)).hexdigest()
            if actual != expected:
                raise RuntimeError('ZIP source mismatch: ' + name)
    sha = digest(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{sha}  {archive.name}\n', encoding='utf8')
    return dict(variant=variant, zip=str(archive.resolve()), bytes=archive.stat().st_size,
                sha256=sha, cpu_tests=tests['tests_run'], syntax_files=len(syntax),
                unchanged_baseline_files=len(shared), source_manifest_verified=True,
                zip_crc_passed=True, gpu_smoke='pending', accuracy='pending')


if __name__ == '__main__':
    reports = [package(v) for v in ('tdm', 'fractional', 'dsmpa')]
    (ROOT / 'delivery_verification.json').write_text(json.dumps(reports, indent=2), encoding='utf8')
    print(json.dumps(reports, ensure_ascii=False, indent=2))
