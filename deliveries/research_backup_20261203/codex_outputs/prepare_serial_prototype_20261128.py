"""复制串接原型所需的冻结来源，不修改原包，也不启动训练。"""
from pathlib import Path
import hashlib
import json
import shutil


def main() -> None:
    """建立独立目录，保留来源与校验记录。"""
    root = Path(__file__).resolve().parent
    source = root / 'sdna_hgate_dual_quick_20261128'
    target = root / 'sdna_secnet_serial_prototype_20261128'
    target.mkdir(exist_ok=False)
    provenance = {}
    for name in ('bundle', 'sdna_vendor', 'reference/sdna'):
        shutil.copytree(source / name, target / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('imp_branch.py', 'expected_data.json', 'references.json'):
        shutil.copy2(source / name, target / name)
    for path in sorted(target.rglob('*')):
        if path.is_file():
            provenance[path.relative_to(target).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(source=str(source), copied_sha256=provenance,
                  purpose='CPU alignment and gradient prototype only; no training launcher')
    (target / 'copied_source_identity.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
