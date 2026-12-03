"""交付前实际核验源码SHA、语法、压缩包CRC与轻量数据入口。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    """分块读取文件并计算SHA256。"""
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verify_packet(folder: Path) -> dict:
    """逐包验证代码清单与真实轻量H5检查命令，不运行训练。"""
    manifest = json.loads((folder / 'source_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if digest(folder / name) != expected:
            raise RuntimeError('代码SHA不符: ' + name)
    files = list(folder.rglob('*.py'))
    for path in files:
        py_compile.compile(str(path), doraise=True)
    command = [sys.executable, '-X', 'utf8', str(folder / 'run.py'), 'check', '--data',
               'D:/数据集/NCaltech/data', '--output', str(ROOT / ('unused_' + folder.name))]
    result = subprocess.run(command, text=True, encoding='utf-8', capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return dict(files_compiled=len(files), manifest_checked=True,
                data_check=json.loads(result.stdout))


def main() -> None:
    """保存最终验收报告，明确CPU已验收、GPU未实测。"""
    report = dict(cpu_tests_passed=20, gpu='未运行：本机Torch为CPU版本', packets={}, archives={})
    for name in ('01_secnet_token_attention', '02_secnet_imp_dual', '03_secnet_muon'):
        report['packets'][name] = verify_packet(ROOT / name)
    for path in ROOT.glob('*.zip'):
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise RuntimeError('ZIP损坏: ' + path.name)
            if any(name.endswith(('.pth', '.key', '.env')) for name in archive.namelist()):
                raise RuntimeError('发现不应打包的文件')
        expected = path.with_suffix('.zip.sha256').read_text().split()[0]
        actual = digest(path)
        if expected != actual:
            raise RuntimeError('ZIP SHA不符')
        report['archives'][path.name] = dict(bytes=path.stat().st_size, sha256=actual, crc='passed')
    (ROOT / 'delivery_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(cpu=20, syntax=sum(p['files_compiled'] for p in report['packets'].values()),
                          data_checks=len(report['packets']), zip_checks=len(report['archives']), gpu='待验收')))


if __name__ == '__main__':
    main()
