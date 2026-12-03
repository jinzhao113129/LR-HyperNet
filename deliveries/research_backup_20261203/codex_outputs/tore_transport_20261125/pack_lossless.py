"""按通道无损打包TORE缓存；只读来源，不改变训练值或原文件。"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np


def digest(path: Path) -> str:
    """分块计算文件SHA256。"""
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def pack_split(archive: zipfile.ZipFile, path: Path, block: int) -> dict:
    """转置浮点通道改善压缩，逐块读回验证字节完全相同。"""
    info = {'blocks': [], 'datasets': {}}
    with h5py.File(path, 'r') as source:
        info['attrs'] = {k: v.item() if isinstance(v, np.generic) else v
                         for k, v in source.attrs.items()}
        for name, dataset in source.items():
            info['datasets'][name] = {'shape': list(dataset.shape),
                                      'dtype': dataset.dtype.str}
            if name != 'data':
                buffer = io.BytesIO()
                np.save(buffer, dataset[:], allow_pickle=False)
                archive.writestr(f'{path.stem}/{name}.npy', buffer.getvalue())
        for start in range(0, len(source['data']), block):
            values = source['data'][start:start + block]
            raw = np.ascontiguousarray(values.transpose(2, 0, 1)).tobytes()
            member = f'{path.stem}/blocks/{start}.bin'
            archive.writestr(member, raw)
            restored = archive.read(member)
            if restored != raw:
                raise ValueError('无损压缩回读不一致')
            info['blocks'].append({'start': start, 'rows': len(values),
                                   'member': member,
                                   'sha256': hashlib.sha256(raw).hexdigest()})
            print(json.dumps({'split': path.stem,
                              'rows': start + len(values),
                              'total': len(source['data'])}), flush=True)
    return info


def pack(source: Path, target: Path, block: int) -> None:
    """输出独立压缩包；完成后才原子改名，原始缓存保持只读。"""
    partial = Path(str(target) + '.partial')
    if target.exists() or partial.exists():
        raise FileExistsError('输出已存在，拒绝覆盖')
    metadata = {'schema': 'tore_channel_zip_v1', 'splits': {},
                'original_manifest': json.loads(
                    (source / 'cache_manifest.json').read_text(encoding='utf-8'))}
    with zipfile.ZipFile(partial, 'x', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for split in ('train', 'test'):
            path = source / (split + '.h5')
            expected = metadata['original_manifest']['splits'][split]['sha256']
            if digest(path) != expected:
                raise ValueError('来源文件SHA与验收清单不一致')
            metadata['splits'][split] = pack_split(archive, path, block)
        archive.writestr('transport.json', json.dumps(metadata))
    partial.replace(target)
    report = {'file': str(target), 'bytes': target.stat().st_size,
              'sha256': digest(target), 'all_blocks_roundtrip_verified': True}
    Path(str(target) + '.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def main() -> None:
    """显式指定输入缓存和新压缩包，只打包，不启动传输或训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--block', type=int, default=100)
    args = parser.parse_args()
    if args.block < 1:
        parser.error('block必须为正整数')
    pack(args.source, args.output, args.block)


if __name__ == '__main__':
    main()
