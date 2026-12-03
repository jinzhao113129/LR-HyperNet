"""持久串行接续：CSA正常完成后评估、冒烟并训练TORE；不终止旧进程。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_quick import ROOT, verify_sources
from tore_data import check_cache, digest


def flag(command: list[str], name: str) -> str:
    """读取冻结训练命令的参数，不猜run_name或权重目录。"""
    return command[command.index(name) + 1]


def checkpoint_dir(previous: Path, manifest: dict) -> Path:
    """按实际log_dir定位CSA权重。"""
    name = flag(manifest['command'], '--log_dir')
    return previous / 'log/classification' / name / 'checkpoints'


def upstream_status(previous: Path, manifest: dict) -> str:
    """只接受正常完成且已有last；PID失联不会被当成完成。"""
    status = manifest.get('status')
    if status == 'completed':
        if manifest.get('returncode') != 0:
            raise RuntimeError('CSA完成状态非零退出')
        if not (checkpoint_dir(previous, manifest) / 'last_checkpoint.pth').is_file():
            raise RuntimeError('CSA标记完成但缺last')
        return 'completed'
    if status == 'failed':
        raise RuntimeError('CSA失败，不自动启动下一项')
    if status != 'running':
        raise RuntimeError('CSA状态未知：' + str(status))
    pid = int(manifest['training_pid'])
    process = Path('/proc') / str(pid)
    if not process.exists():
        return 'pid_missing'
    if (process / 'cwd').resolve() != previous.resolve():
        raise RuntimeError('CSA PID已复用或工作目录不符')
    return 'running'


def write_state(output: Path, phase: str, **values: object) -> None:
    """原子更新本队列状态，保存时间及实际子进程信息。"""
    state = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)
    partial = output / 'state.tmp'
    partial.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    partial.replace(output / 'state.json')


def wait_previous(args: argparse.Namespace) -> dict:
    """每60秒查实际状态；异常PID连续两次失联则失败，不猜测重启。"""
    missing = 0
    while True:
        manifest = json.loads((args.previous_run / 'launch_manifest.json').read_text())
        status = upstream_status(args.previous_run, manifest)
        if status == 'completed':
            return manifest
        missing = missing + 1 if status == 'pid_missing' else 0
        if missing >= 2:
            raise RuntimeError('CSA进程失联且没有正常完成记录，停止接续')
        write_state(args.output, 'waiting_for_csa', upstream=status,
                    training_pid=manifest['training_pid'])
        time.sleep(args.poll)


def wait_cache_upload(args: argparse.Namespace) -> None:
    """缓存清单最后上传；未到齐只等待，不读取半文件或占GPU。"""
    while not (args.cache / 'cache_manifest.json').is_file():
        previous = json.loads((args.previous_run / 'launch_manifest.json').read_text())
        if previous.get('status') == 'failed':
            raise RuntimeError('上传期间CSA已失败，停止接续')
        verify_sources()
        write_state(args.output, 'waiting_for_cache_upload', upstream=previous.get('status'),
                    queue_pid=os.getpid())
        time.sleep(args.poll)


def run_step(output: Path, name: str, command: list[str], env: dict) -> None:
    """独立日志执行一项；失败即终止接续，不覆盖旧步骤结果。"""
    with (output / (name + '.log')).open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_state(output, name, child_pid=process.pid, command=command)
        code = process.wait()
    if code:
        raise RuntimeError(f'{name}退出码{code}，见独立日志')


def evaluate_four(args: argparse.Namespace, manifest: dict, env: dict) -> None:
    """CSA收尾固定seed42/batch8评估best/last的raw/EMA，保留逐样本预测。"""
    weights = checkpoint_dir(args.previous_run, manifest)
    for stem in ('best', 'last'):
        for mode in ('raw', 'ema'):
            name = 'csa_' + stem + '_' + mode
            run_step(args.output, name + '_idle', [sys.executable,
                str(ROOT / 'wait_gpu_idle.py'), '--timeout', '600'], env)
            run_step(args.output, name, [sys.executable,
                str(args.previous_packet / 'evaluate.py'), '--checkpoint',
                str(weights / (stem + '_checkpoint.pth')), '--data', str(args.data),
                '--output', str(args.output / (name + '.npz')), '--weights', mode,
                '--seed', '42', '--batch', '8'], env)


def preflight(args: argparse.Namespace) -> None:
    """开始等待前检查完整缓存、匹配数据源及冻结的CSA命令。"""
    verify_sources()
    cache = check_cache(args.cache)
    previous = json.loads((args.previous_run / 'launch_manifest.json').read_text())
    command = previous['command']
    if '--cross_space_attention' not in command or any(k in command for k in ('--hyperbolic_gate', '--remote_g16')):
        raise ValueError('前序不是预定的独立CSA任务')
    if (flag(command, '--batch_size'), flag(command, '--grad_accum')) != ('8', '4'):
        raise ValueError('前序CSA配置不符')
    for split in ('train', 'test'):
        if digest(args.data / (split + '.h5')) != cache['source_sha256'][split]:
            raise ValueError('原始数据与已验收TORE缓存不匹配')
    if not (args.previous_packet / 'evaluate.py').is_file():
        raise FileNotFoundError('缺CSA冻结评估入口')
    if args.run_root.exists() or Path(str(args.run_root) + '.smoke_b8.json').exists():
        raise FileExistsError('TORE输出已存在，不重复启动或自动续训')


def execute(args: argparse.Namespace) -> None:
    """同一TORE输出只允许一个队列；不依赖客户端在线。"""
    import fcntl
    args.run_root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.run_root.parent / (args.run_root.name + '.queue.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True, exist_ok=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0',
                   CACHE_ROOT=str(args.cache), RUN_ROOT=str(args.run_root),
                   PYTHON_BIN=sys.executable)
        try:
            write_state(args.output, 'preflight', queue_pid=os.getpid())
            wait_cache_upload(args)
            preflight(args)
            manifest = wait_previous(args)
            evaluate_four(args, manifest, env)
            run_step(args.output, 'tore_smoke_and_train', ['bash', str(ROOT / 'run_next.sh')], env)
            write_state(args.output, 'completed', queue_pid=os.getpid(),
                        run_root=str(args.run_root))
        except Exception as error:
            write_state(args.output, 'failed', error=repr(error), queue_pid=os.getpid())
            raise


def main() -> None:
    """仅显式execute启动队列；默认打印命令，不占GPU。"""
    parser = argparse.ArgumentParser()
    for name in ('previous-run', 'previous-packet', 'cache', 'data', 'run-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--poll', type=int, default=60)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.poll < 5:
        parser.error('检查间隔至少5秒')
    for key in ('previous_run', 'previous_packet', 'cache', 'data', 'run_root', 'output'):
        setattr(args, key, getattr(args, key).resolve())
    if args.execute:
        execute(args)
    else:
        print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}))


if __name__ == '__main__':
    main()
