"""建立SECNet只读来源索引；不搬移文件、不扫描凭据内容、不接触GPU。"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = Path('D:/数据集/NCaltech')
OTHER_DATA = [Path('D:/数据集') / name for name in ['NCaltech(4)', 'CIFAR10DVS', 'DVSGeture']]
PAPERS = Path('D:/论文')
SKIP_DIRS = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', '.cache', '.ssh',
             'site-packages', '.tox', '.mypy_cache', '.pytest_cache'}
SKIP_NAMES = {'.env', '.env.local', 'secrets.json', 'credentials.json'}
# 2026-11-25 目录归档后：早期仓库统一位于 _archive/legacy_repos/ 下。
ARCHIVE = ROOT / '_archive' / 'legacy_repos'
EXTERNAL = {'SECNet_official', 'SECNet_ICML'}
RESEARCH = {'eventhyperbolic', 'event-camera-rps', 'eventcontract', 'EventContrast_clone_test'}


def digest(path: Path, normalized: bool = False) -> str:
    """计算摘要；文本归一化摘要仅消除CRLF差异，不代表语义等价。"""
    result = hashlib.sha256()
    if normalized:
        result.update(path.read_bytes().replace(b'\r\n', b'\n'))
    else:
        with path.open('rb') as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                result.update(block)
    return result.hexdigest()


def git(root: Path, *args: str) -> str | None:
    """只执行本地只读Git命令，失败返回None。"""
    result = subprocess.run(['git', '-C', str(root), *args], capture_output=True,
                             text=True, encoding='utf-8', errors='replace')
    return result.stdout.strip() if result.returncode == 0 else None


def repo_info(root: Path) -> dict:
    """读取远端配置和本地版本，不将缓存tracking ref声称为实时GitHub。"""
    origin = git(root, 'remote', 'get-url', 'origin')
    if origin and '://' in origin:
        parsed = urlsplit(origin)
        origin = urlunsplit((parsed.scheme, parsed.hostname or '', parsed.path, '', ''))
    status = git(root, 'status', '--porcelain', '--untracked-files=normal')
    lines = status.splitlines() if status else []
    return dict(path=str(root), origin=origin, head=git(root, 'rev-parse', 'HEAD'),
        branch=git(root, 'branch', '--show-current'),
        cached_origin_main=git(root, 'rev-parse', 'origin/main'),
        tracked_change_entries=sum(not row.startswith('??') for row in lines),
        untracked_entries=sum(row.startswith('??') for row in lines),
        verification='local_metadata_only_not_live_remote')


def bucket(path: Path) -> str:
    """按实际目录归类；类别是用途索引，不能单独证明作者来源。"""
    if DATA == path or DATA in path.parents:
        if path.name in ('Caltech101.zip', 'ncaltech101_raw.zip'):
            return 'raw_dataset_archive'
        return 'local_dataset_or_checkpoint_copy'
    if any(folder == path or folder in path.parents for folder in OTHER_DATA):
        return 'other_local_event_dataset_or_checkpoint'
    if PAPERS in path.parents:
        return 'external_paper_library_mixed_topics'
    relative = path.relative_to(ROOT)
    parts = relative.parts
    # 归档目录内的早期仓库按原名归类
    if len(parts) > 1 and parts[0] == '_archive' and parts[1] == 'legacy_repos':
        top = parts[2]
        if top in EXTERNAL:
            return 'official_repository_checkout'
        if top == 'SECNet':
            return 'historical_tools_and_reconstruction_mixed'
        if top == 'eventhyperbolic':
            return 'separate_event_detection_project_with_shared_raw_data'
        if top in ('eventcontract', 'EventContrast_clone_test'):
            return 'separate_event_software_testing_project_not_secnet_mainline'
        return 'early_or_parallel_reference_project'
    top = parts[0]
    if top in EXTERNAL:
        return 'official_repository_checkout'
    if top == 'SECNet':
        return 'historical_tools_and_reconstruction_mixed'
    if top == 'secnet-hyperbolic':
        if len(parts) > 1 and parts[1] == 'SECNet_official':
            return 'embedded_official_reference_copy'
        if 'deliveries' in parts:
            return 'full_training_delivery'
        if 'local_edit' in parts:
            return 'development_model_and_tool_sources'
        return 'maintained_research_repository'
    if top == 'codex_analysis_data':
        return 'downloaded_or_derived_analysis_results'
    if top == 'codex_outputs':
        if any(part.startswith(('cross_space_', 'hgate_cosine_', 'tore_history_'))
               for part in parts):
            return 'isolated_experiment_snapshot_or_package'
        return 'local_generated_report_or_analysis'
    if top == '论文':
        return 'paper_or_reference_material_not_project_result'
    if top in RESEARCH:
        if top == 'eventhyperbolic':
            return 'separate_event_detection_project_with_shared_raw_data'
        if top in ('eventcontract', 'EventContrast_clone_test'):
            return 'separate_event_software_testing_project_not_secnet_mainline'
        return 'early_or_parallel_reference_project'
    return 'root_project_note_or_reference'


def collect_paths() -> list[Path]:
    """只收集相关工程与论文；明确排除HorizonForge/课程目录和秘密文件。"""
    folders = ['secnet-hyperbolic', 'SECNet', 'codex_analysis_data',
               'codex_outputs', '论文']
    # 归档早期仓库：按 _archive/legacy_repos/<原名> 定位
    folders += [str(ARCHIVE / name) for name in
                ['SECNet', 'SECNet_official', 'SECNet_ICML', *sorted(RESEARCH)]]
    result = []
    for folder in [Path(name) if Path(name).is_absolute() else ROOT / name
                   for name in folders] + [DATA, *OTHER_DATA, PAPERS]:
        if not folder.exists():
            continue
        for current, dirs, files in os.walk(folder):
            dirs[:] = [name for name in dirs if name not in SKIP_DIRS
                       and not name.startswith(('.venv', 'venv', 'env_'))]
            for name in files:
                path = Path(current) / name
                if OUT in path.parents or path == OUT:
                    continue
                if name in SKIP_NAMES or name.startswith('.env') or path.suffix in ('.key', '.pem', '.pyc'):
                    continue
                result.append(path)
    selected = ['SECNet', 'Codex', '项目梳理', '论文笔记覆盖', '三篇新论文', '实验三报告']
    result += [p for p in ROOT.iterdir() if p.is_file() and p.suffix == '.md'
               and any(word in p.name for word in selected)]
    terms = ('secnet', 'lr-hyper', 'point', 'event', 'g16', '双曲', '事件')
    result += [p for p in (ROOT / 'docs').rglob('*.md')
               if any(term in str(p.relative_to(ROOT / 'docs')).lower() for term in terms)]
    return sorted(set(result))


def file_rows(paths: list[Path]) -> list[dict]:
    """记录路径、大小、修改时间与小型源码摘要；不输出文件正文。"""
    rows = []
    code_names = {'FECNet.py', 'FECNet_official.py', 'FECNet_large.py',
        'official_FECNet_backup.py', 'official_FECNet_0729.py', 'modules.py',
        'local_remote_grouper_v2.py', 'train_frequency.py', 'train_frequency_ncaltech.py',
        'generate_ncaltech101.py', 'stage2_modules.py', 'stage2_train.py'}
    for path in paths:
        stat = path.stat()
        row = dict(path=str(path), bytes=stat.st_size, group=bucket(path),
            modified_local=datetime.fromtimestamp(stat.st_mtime).isoformat(timespec='seconds'))
        if path.name in code_names and stat.st_size < 2_000_000:
            row['sha256'] = digest(path)
            row['sha256_lf_normalized'] = digest(path, normalized=True)
        rows.append(row)
    return rows


def h5_metadata(paths: list[Path]) -> list[dict]:
    """只读全部本地相关H5的shape、标签和mark；data不全量载入。"""
    import h5py
    import numpy as np
    rows = []
    for path in paths:
        if path.suffix != '.h5':
            continue
        row = dict(path=str(path), bytes=path.stat().st_size)
        try:
            with h5py.File(path) as source:
                row['datasets'] = {key: dict(shape=list(value.shape), dtype=str(value.dtype))
                    for key, value in source.items() if isinstance(value, h5py.Dataset)}
                for name in ('label', 'mark'):
                    if name in source:
                        value = source[name][:]
                        row[name + '_unique'] = int(len(np.unique(value)))
                row['attrs_names'] = list(source.attrs.keys())
            if any(folder in path.parents for folder in [DATA, OTHER_DATA[0]]) and path.name.startswith(('train', 'test')):
                row['sha256'] = digest(path)
        except Exception as error:
            row['error'] = type(error).__name__
        rows.append(row)
    return rows


def verify_snapshot(folder: Path) -> dict:
    """读取现有冻结清单，对支持的摘要格式复核，不修改快照。"""
    path = folder / 'source_manifest.json'
    report = dict(path=str(folder), manifest_exists=path.exists(), verified=0, mismatches=[])
    if not path.exists():
        return report
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    for name, value in manifest.items():
        expected = value.get('sha256') if isinstance(value, dict) else value
        if not isinstance(expected, str) or len(expected) != 64:
            report['unsupported_manifest_schema'] = True
            continue
        bundle_keys = ('models/', 'tools/', 'stage2/', 'augment_data.py', 'provider_data.py')
        base = folder / 'bundle' if name.startswith(bundle_keys) else folder
        source = base / name
        if not source.is_file() or digest(source) != expected:
            report['mismatches'].append(name)
        else:
            report['verified'] += 1
    return report


def main() -> None:
    """保存文件索引、仓库元数据、H5清单和重复源码组，不搬移原文件。"""
    paths = collect_paths()
    rows = file_rows(paths)
    with (OUT / 'file_inventory.jsonl').open('w', encoding='utf-8') as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + '\n')
    repos = [repo_info(ARCHIVE / name) for name in ['SECNet_official', 'SECNet_ICML']]
    repos += [repo_info(ROOT / 'secnet-hyperbolic'),
              repo_info(ARCHIVE / 'EventContrast_clone_test')]
    groups = defaultdict(list)
    for row in rows:
        if 'sha256_lf_normalized' in row:
            groups[row['sha256_lf_normalized']].append(row['path'])
    duplicates = [dict(sha256_lf_normalized=key, paths=value) for key, value in groups.items() if len(value) > 1]
    snapshots = [verify_snapshot(ROOT / 'codex_outputs' / name) for name in
        ['cross_space_attention_20261123', 'cross_space_attention_v1_1_20261124',
         'cross_space_attention_single_20261124', 'hgate_cosine_quick_20261123',
         'tore_history_quick_20261125']]
    report = dict(total_files=len(rows), groups=dict(Counter(row['group'] for row in rows)),
        repositories=repos, h5=h5_metadata(paths), duplicate_source_groups=duplicates,
        snapshots=snapshots, unchanged_original_files=True,
        remote_claims_status='HPC/GitHub locations supplied by user; not independently queried this run')
    (OUT / 'inventory_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(files=len(rows), repositories=repos, snapshots=snapshots), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
