"""统一选择空闲可见GPU，保留物理身份，不干预已有计算进程。"""
from __future__ import annotations

import csv
import os
import subprocess


def inventory() -> list[dict]:
    """读取物理GPU状态与计算进程，返回带UUID的清单。"""
    fields = 'index,uuid,name,memory.total,memory.used,utilization.gpu'
    result = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'], text=True)
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
         '--format=csv,noheader,nounits'], text=True)
    busy = {r[0].strip() for r in csv.reader(apps.splitlines()) if len(r) == 2}
    rows = []
    for row in csv.reader(result.splitlines()):
        index, uuid, name, total, used, utilization = [v.strip() for v in row]
        rows.append(dict(index=int(index), uuid=uuid, name=name,
                         memory_total_mib=int(total), memory_used_mib=int(used),
                         utilization=int(utilization), compute_busy=uuid in busy))
    return rows


def choose_gpu(rows: list[dict], visible: str | None) -> dict:
    """按外部可见顺序选首张空闲卡；外部空列表不擅自开放设备。"""
    candidates = rows
    if visible is not None:
        candidates = []
        for ordinal, token in enumerate(visible.split(',')):
            token = token.strip()
            matches = [r for r in rows if token and
                       (token == str(r['index']) or
                        (token.startswith('GPU-') and r['uuid'].startswith(token)))]
            if len(matches) != 1:
                raise RuntimeError('可见设备为空、不可识别或UUID不唯一：' + token)
            candidates.append(dict(matches[0], logical_device=ordinal))
    for row in candidates:
        if not row['compute_busy'] and row['memory_used_mib'] <= 1024 and row['utilization'] <= 5:
            return dict(row, logical_device=row.get('logical_device', 0))
    raise RuntimeError('所有允许的GPU都忙，未启动；不终止任何进程')


def configure_gpu() -> dict:
    """在CUDA初始化之前设置环境，并记录进程内逻辑编号。"""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    if visible != '0':
        raise RuntimeError('本轮仅GPU0获准，拒绝其他设备设置')
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    selected = choose_gpu(inventory(), visible)
    if visible is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = selected['uuid']
    selected['cuda_visible_devices'] = os.environ['CUDA_VISIBLE_DEVICES']
    return selected
