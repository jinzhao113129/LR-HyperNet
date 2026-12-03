"""仅冻结本独立包源码，不扫描外部仓库、数据或凭据。"""
from __future__ import annotations

import json
from pathlib import Path

from raw_io import sha256


def main() -> None:
    """记录全部Python及操作说明摘要，供启动/冒烟/评估检查。"""
    root = Path(__file__).resolve().parent
    paths = list(root.rglob('*.py')) + list(root.glob('*.sh'))
    paths += [root / 'README.md', root / 'PROVENANCE.md']
    manifest = {str(path.relative_to(root)).replace('\\', '/'): sha256(path)
                for path in sorted(paths) if '__pycache__' not in path.parts}
    (root / 'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(files=len(manifest))))


if __name__ == '__main__':
    main()
