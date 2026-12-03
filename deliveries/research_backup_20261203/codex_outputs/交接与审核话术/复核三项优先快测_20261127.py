"""重新实跑三个准备包的CPU检查，验证压缩包与当前源码完全对应。"""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['peconv_replace_quick_20261127', 'aux_supervision_quick_20261127',
         'imp_guidance_quick_20261127']


def digest(data: bytes) -> str:
    """计算字节内容的SHA256。"""
    return hashlib.sha256(data).hexdigest()


def verify(name: str) -> dict:
    """实跑单包测试、比对目录/压缩包manifest并保存完整输出。"""
    folder = ROOT / name
    result = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'unittest',
                             'discover', '-p', 'test*.py', '-v'], cwd=folder,
                            capture_output=True, text=True, encoding='utf-8')
    log = result.stdout + result.stderr
    (ROOT / '交接与审核话术' / (name + '_复跑.log')).write_text(log, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('测试失败: ' + name)
    count = int(re.search(r'Ran (\d+) tests', log).group(1))
    archive = folder.with_suffix('.zip')
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        manifest = json.loads(zipped.read(name + '/source_manifest.json'))
        for file, expected in manifest.items():
            assert digest((folder / file).read_bytes()) == expected, file
            assert digest(zipped.read(name + '/' + file)) == expected, file
        for file in ('README.md', 'start.sh', 'job.json', '给豆包.txt'):
            assert zipped.read(name + '/' + file) == (folder / file).read_bytes()
    actual = digest(archive.read_bytes())
    assert archive.with_suffix('.zip.sha256').read_text().split()[0] == actual
    return dict(name=name, cpu_passed=count, zip_sha256=actual,
                source_and_zip_equal=True, gpu_smoke='未运行', accuracy_gain='未验证')


if __name__ == '__main__':
    rows = [verify(name) for name in NAMES]
    report = dict(date='2026-11-27', experiments=rows,
                  cpu_total=sum(row['cpu_passed'] for row in rows),
                  status='代码准备通过；GPU稳定性及提点有效性尚未验收')
    target = ROOT / '交接与审核话术/三项优先快测_实跑复核_20261127.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
