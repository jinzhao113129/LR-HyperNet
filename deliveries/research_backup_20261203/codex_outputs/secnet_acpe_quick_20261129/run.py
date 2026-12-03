"""单路SECNet独立组件快测：检查→冒烟→训练→评估。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from components import component_diagnostics

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'bundle'), str(ROOT / 'bundle/models')]


def write_json(path: Path, value: dict) -> None:
    """原子保存JSON，避免中断留下半个文件。"""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha256(path: Path) -> str:
    """分块计算SHA256，不一次性读取数据文件。"""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source_identity() -> str:
    """核验准备包代码，返回固定代码清单SHA。"""
    manifest = json.loads((ROOT / 'source_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if sha256(ROOT / name) != expected:
            raise RuntimeError('源码校验失败: ' + name)
    return sha256(ROOT / 'source_manifest.json')


def select_gpu(index: int) -> dict:
    """只用命令指定的一张物理卡；已有计算进程则退出，不选择其他卡。"""
    fields = 'index,uuid,name,memory.total,memory.used,utilization.gpu'
    command = ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits']
    lines = subprocess.check_output(command, text=True).splitlines()
    rows = [line.split(',') for line in lines]
    row = next((r for r in rows if int(r[0]) == index), None)
    if row is None:
        raise RuntimeError('指定GPU不存在')
    _, uuid, name, total, used, util = [s.strip() for s in row]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible not in (str(index), uuid):
        raise RuntimeError('外部CUDA_VISIBLE_DEVICES与--gpu不一致；请只指定同一张卡')
    applications = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
         '--format=csv,noheader,nounits'], text=True)
    if uuid in applications or int(used) > 1024 or int(util) > 5:
        raise RuntimeError('指定GPU忙，未启动且不终止任何进程')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    return dict(physical_index=index, uuid=uuid, name=name,
                total_mib=int(total), logical_device=0)


def seed_all(seed: int) -> None:
    """固定Python、NumPy、CPU/CUDA随机数与cuDNN策略。"""
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state() -> dict:
    """保存主进程全部随机状态；加载器num_workers=0无额外worker状态。"""
    import numpy as np
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state: dict) -> None:
    """恢复checkpoint对应随机序列。"""
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def inspect_data(directory: Path) -> dict:
    """检查百度单窗3596/934及全样本值域，比较准备时的数据SHA。"""
    import h5py
    import numpy as np
    expected = json.loads((ROOT / 'expected_data.json').read_text(encoding='utf-8'))
    result = {}
    for split, count in [('train', 3596), ('test', 934)]:
        path = directory / (split + '.h5')
        digest = sha256(path)
        if digest != expected[split]['sha256']:
            raise ValueError(split + '数据SHA不同，不是准备包冻结的轻量数据')
        with h5py.File(path, 'r') as source:
            if source['data'].shape != (count, 10240, 4):
                raise ValueError('错误形状: ' + split)
            labels = np.asarray(source['label']).reshape(-1)
            marks = np.asarray(source['mark']).reshape(-1)
            if len(labels) != count or len(marks) != count or not np.isin(labels, range(101)).all():
                raise ValueError('label/mark无效')
            for start in range(0, count, 32):
                data = source['data'][start:start + 32]
                if not np.isfinite(data).all() or data[..., :3].min() < -1e-6 or data[..., :3].max() > 1 + 1e-6:
                    raise ValueError('t/x/y必须是有限[0,1]')
                if not np.isin(data[..., 3], [-1, 1]).all():
                    raise ValueError('极性必须为-1/+1')
        result[split] = dict(sha256=digest, count=count)
    return result


def make_model(job: str, tiny: bool = False):
    """正式任务只有单路三组件；baseline/旧分派仅供CPU回归。"""
    from FECNet import FECNet
    from components import install_component
    kwargs = dict(global_readout='attention' if job == 'token' else 'off')
    if tiny:
        kwargs['group_number'] = [96, 48, 24, 12]
    model = FECNet(num_classes=101, **kwargs)
    if job == 'dual':
        from imp_branch import DualBranch
        return DualBranch(model, size=16 if tiny else 128,
                          widths=(4, 8, 12, 16) if tiny else (64, 128, 256, 512))
    return install_component(model, job if job in ('ece', 'acpe', 'attenfeed') else 'off')


def make_optimizer(model, job: str):
    """AdamW沿用快测；Muon仅对隐藏矩阵启用，分组完整记录。"""
    import torch
    if job != 'muon':
        return torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001), []
    from muon_optimizer import MuonWithAdamW, parameter_groups
    groups, partition = parameter_groups(model, .001, .02, .0001)
    return MuonWithAdamW(groups), partition


def smoothed_ce(logits, labels):
    """逐字义沿用快测eps=.2/(C-1)标签平滑，不换成Torch不同定义。"""
    import torch
    classes = logits.shape[-1]
    target = torch.zeros_like(logits).scatter_(1, labels[:, None], 1)
    target = target * .8 + (1 - target) * (.2 / (classes - 1))
    return -(target * logits.log_softmax(-1)).sum(-1).mean()


def model_loss(model, logits, labels):
    """双路对16步融合logits分别平滑监督；其余使用原快测分类损失。"""
    if hasattr(model, 'temporal_logits'):
        sequence = model.temporal_logits
        return smoothed_ce(sequence.flatten(0, 1), labels.repeat(sequence.shape[0]))
    return smoothed_ce(logits, labels)


def data_loaders(directory: Path, batch: int):
    """完全复用已有augment3函数，增强后14384条；两路共享同一事件tensor。"""
    import h5py
    import numpy as np
    import torch
    from augment_data import augment_train_data
    datasets = []
    for split in ('train', 'test'):
        with h5py.File(directory / (split + '.h5'), 'r') as source:
            data, labels, marks = [np.asarray(source[k]) for k in ('data', 'label', 'mark')]
        if split == 'train':
            data, labels, marks = augment_train_data(data, labels, marks, n_versions=3)
        datasets.append(torch.utils.data.TensorDataset(
            torch.as_tensor(data, dtype=torch.float32),
            torch.as_tensor(labels.reshape(-1), dtype=torch.long)))
    return [torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=(i == 0),
                                       drop_last=(i == 0), num_workers=0)
            for i, ds in enumerate(datasets)]


def evaluate(model, loader) -> dict:
    """原顺序评估所有样本，包括尾batch；不读标签作决策。"""
    import torch
    model.eval()
    targets, predictions, scores = [], [], []
    loss_sum = 0.
    with torch.inference_mode():
        for data, labels in loader:
            logits = model(data.cuda().transpose(1, 2))
            loss_sum += float(smoothed_ce(logits, labels.cuda())) * len(labels)
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(-1).cpu().tolist())
            scores.extend(logits.cpu().tolist())
    correct = sum(a == b for a, b in zip(targets, predictions))
    return dict(acc=100 * correct / len(targets), correct=correct, count=len(targets),
                loss=loss_sum / len(targets), labels=targets, predictions=predictions, logits=scores)


def ema_update(ema, model) -> None:
    """每次optimizer.step后更新EMA；非浮点buffer直接复制。"""
    import torch
    with torch.no_grad():
        for name, value in model.state_dict().items():
            target = ema.state_dict()[name]
            if value.is_floating_point():
                target.mul_(.999).add_(value, alpha=.001)
            else:
                target.copy_(value)


def train_epoch(model, loader, optimizer, ema, accum: int) -> dict:
    """FP32累积训练；尾部不足累积窗口按实际微批次数归一化。"""
    import torch
    model.train()
    correct, total, loss_sum = 0, 0, 0.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for index, (data, labels) in enumerate(loader):
        if index % accum == 0:
            optimizer.zero_grad(set_to_none=True)
        labels = labels.cuda()
        logits = model(data.cuda().transpose(1, 2))
        loss = model_loss(model, logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('训练loss非有限')
        divisor = min(accum, len(loader) - index // accum * accum)
        (loss / divisor).backward()
        if (index + 1) % accum == 0 or index + 1 == len(loader):
            if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('训练梯度非有限')
            optimizer.step()
            ema_update(ema, model)
        total += len(labels)
        correct += int((logits.argmax(-1) == labels).sum())
        loss_sum += float(loss.detach()) * len(labels)
        if (index + 1) % 100 == 0:
            print(f'batch {index + 1}/{len(loader)} loss={loss_sum / total:.4f}', flush=True)
    torch.cuda.synchronize()
    return dict(acc=100 * correct / total, loss=loss_sum / total,
                seconds=time.perf_counter() - start,
                peak_reserved=torch.cuda.max_memory_reserved(), diagnostics_last_train_batch=component_diagnostics(model))


def smoke(args, config: dict) -> None:
    """真实10240点五步前反向，使用实际优化器，记录各支路梯度与显存。"""
    import h5py
    import torch
    with h5py.File(args.data / 'train.h5', 'r') as source:
        points = torch.tensor(source['data'][:args.batch]).cuda().transpose(1, 2)
        labels = torch.tensor(source['label'][:args.batch].reshape(-1)).long().cuda()
    model = make_model(config['job']).cuda().train()
    ema = copy.deepcopy(model).eval()
    optimizer, partition = make_optimizer(model, config['job'])
    torch.cuda.reset_peak_memory_stats()
    rows = []
    allocated = 0
    for step in range(5):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model(points)
        loss = model_loss(model, logits, labels)
        loss.backward()
        gradients = {name: float(param.grad.norm()) for name, param in model.named_parameters()
                     if param.grad is not None}
        if not torch.isfinite(loss) or not gradients or not all(__import__('math').isfinite(v) for v in gradients.values()):
            raise FloatingPointError('冒烟非有限loss/梯度')
        optimizer.step()
        ema_update(ema, model)
        torch.cuda.synchronize()
        rows.append(dict(step=step + 1, loss=float(loss.detach()),
                         seconds=time.perf_counter() - start, gradients=gradients, diagnostics=component_diagnostics(model)))
        allocated = max(allocated, torch.cuda.max_memory_allocated())
    memory = torch.cuda.max_memory_reserved()
    passed = memory <= config['gpu']['total_mib'] * 1024 ** 2 * .9
    if config['job'] in ('dual', 'sdna_hgate_dual'):
        passed &= all(any(k.startswith(prefix) and v > 0 for k, v in r['gradients'].items())
                      for r in rows for prefix in ('secnet.', 'snn.', 'fusion_head.'))
    if config['job'] == 'sdna_hgate_dual':
        for index in range(len(model.secnet.hyper_gates)):
            prefix = f'secnet.hyper_gates.{index}.'
            passed &= any(k.startswith(prefix) and v > 0
                          for row in rows for k, v in row['gradients'].items())
    markers = {
        'ece': ['embed_dim.stem_xyz.0.', 'embed_dim.stem_rel.0.', 'embed_dim.fuse_gate.0.'],
        'acpe': ['embed_dim.encoder.spatial_conv.weight', 'embed_dim.encoder.temporal_conv.weight',
                 'embed_dim.encoder.gate.0.'],
        'attenfeed': ['conv_list.2.q_proj.', 'conv_list.2.v_proj.']}
    for marker in markers.get(config['job'], []):
        passed &= any(marker in name and norm > 0
                      for row in rows for name, norm in row['gradients'].items())
    if config['job'] == 'token':
        passed &= all(any(k.startswith('global_readout.') and v > 0
                          for k, v in r['gradients'].items()) for r in rows)
    write_json(args.output, dict(passed=bool(passed), identity=config, results=rows,
                                peak_allocated=allocated, peak_reserved=memory,
                                examples_per_second=args.batch * 4 / sum(r['seconds'] for r in rows[1:]),
                                parameter_count=sum(p.numel() for p in model.parameters()),
                                parameter_partition=partition))
    if not passed:
        raise RuntimeError('冒烟未满足10%显存余量或分支梯度条件')


def save_checkpoint(path: Path, payload: dict) -> None:
    """原子写checkpoint，保留best与last两个独立文件。"""
    import torch
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def restore_training(args, config, model, optimizer, scheduler, ema):
    """显式续训且严格核对代码/数据/配置；恢复随机数、早停与调度器。"""
    import torch
    if not args.resume:
        return 0, -1., 0
    payload = torch.load(args.resume, map_location='cpu', weights_only=False)
    if payload['identity'] != config:
        raise ValueError('续训数据/源码/GPU/批量/协议身份不同，拒绝恢复')
    model.load_state_dict(payload['model'], strict=True)
    ema.load_state_dict(payload['ema'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'])
    return payload['epoch'] + 1, payload['best_acc'], payload['no_improve']


def train(args, config: dict) -> None:
    """100轮上限、15轮无提升早停；不自动加载任何历史实验权重。"""
    import torch
    model = make_model(config['job']).cuda()
    ema = copy.deepcopy(model).eval()
    optimizer, partition = make_optimizer(model, config['job'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
    train_loader, test_loader = data_loaders(args.data, args.batch)
    start, best, no_improve = restore_training(args, config, model, optimizer, scheduler, ema)
    write_json(args.output / 'manifest.json', dict(identity=config, parameter_partition=partition,
                                                 torch_version=torch.__version__))
    for epoch in range(start, 100):
        training = train_epoch(model, train_loader, optimizer, ema, 32 // args.batch)
        testing = evaluate(model, test_loader)
        improved = testing['acc'] > best
        best = max(best, testing['acc'])
        no_improve = 0 if improved else no_improve + 1
        scheduler.step()
        payload = dict(epoch=epoch, model=model.state_dict(), ema=ema.state_dict(),
                       optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                       identity=config, best_acc=best, no_improve=no_improve, rng=rng_state())
        save_checkpoint(args.output / 'last.pth', payload)
        if improved:
            save_checkpoint(args.output / 'best.pth', payload)
        row = dict(epoch=epoch + 1, train=training,
                   test={k: v for k, v in testing.items() if k not in ('labels', 'predictions', 'logits')},
                   best=best, no_improve=no_improve, lr=scheduler.get_last_lr(), diagnostics_last_eval_batch=component_diagnostics(model))
        with (args.output / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        if no_improve >= 15:
            break


def final_evaluation(args, config: dict) -> None:
    """同batch/seed42分别评估best/last raw/EMA，保存标签、mark与逐样本logits。"""
    import h5py
    import numpy as np
    import torch
    with h5py.File(args.data / 'test.h5', 'r') as source:
        points = torch.tensor(source['data'][:], dtype=torch.float32)
        labels = torch.tensor(source['label'][:].reshape(-1), dtype=torch.long)
        marks = source['mark'][:].reshape(-1)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(points, labels), batch_size=args.batch)
    summary = {}
    for checkpoint in ('best', 'last'):
        payload = torch.load(args.output / (checkpoint + '.pth'), map_location='cpu', weights_only=False)
        if payload['identity'] != config:
            raise ValueError('评估身份与checkpoint不匹配')
        for weights in ('model', 'ema'):
            seed_all(42)
            model = make_model(config['job']).cuda()
            model.load_state_dict(payload[weights], strict=True)
            seed_all(42)
            result = evaluate(model, loader)
            name = checkpoint + ('_raw' if weights == 'model' else '_ema')
            np.savez_compressed(args.output / (name + '.npz'), y_true=result['labels'],
                                y_pred=result['predictions'], logits=result['logits'], mark=marks,
                                eval_seed=42, batch=args.batch)
            summary[name] = {k: result[k] for k in ('acc', 'correct', 'count', 'loss')}
            del model
            torch.cuda.empty_cache()
    write_json(args.output / 'evaluation.json', summary)


def main() -> None:
    """入口默认仅check；smoke与train均需显式命令，训练必须先通过同配置冒烟。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('check', 'smoke', 'train', 'evaluate'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch', type=int, choices=(4, 8, 16), default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', type=Path)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if json.loads((ROOT / 'job.json').read_text(encoding='utf-8'))['job'] != 'acpe':
        raise ValueError('Frozen component mismatch')
    config = dict(job=json.loads((ROOT / 'job.json').read_text(encoding='utf-8'))['job'],
                  sources=source_identity(), data=inspect_data(args.data), batch=args.batch,
                  seed=42, epochs=100, patience=15, augment=3, ema=.999, accum=32 // args.batch)
    config['architecture'] = {'component': 'acpe', 'snn': False, 'hgate': False, 'csa': False, 'g16': False, 'external_pretraining': False, 'raw_input': 't,x,y,p; same augmented points', 'ece_order': None, 'acpe_grid': [32, 32, 16], 'acpe_duplicate_policy': 'mean for convolution, return all original points', 'attenfeed_heads': None, 'attenfeed_hidden': None, 'fft': 'both preserved; no reordering of downstream point stream', 'loss': 'unchanged smoothed CE eps0.2'}
    if args.action == 'check':
        print(json.dumps(config, indent=2))
        return
    config['gpu'] = select_gpu(args.gpu)
    seed_all(42)
    if args.action == 'smoke':
        if args.output.exists():
            raise FileExistsError('冒烟输出已存在，请更换文件名')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        smoke(args, config)
        return
    if args.action == 'train':
        gate = json.loads(args.smoke.read_text()) if args.smoke else {}
        if not gate.get('passed') or gate.get('identity') != config:
            raise ValueError('必须先提供相同GPU/源码/数据/batch的五步冒烟通过记录')
        if args.resume and (args.resume.resolve() != (args.output / 'last.pth').resolve()):
            raise ValueError('仅允许从本输出目录last.pth续训')
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
        lock = args.output / '.running.lock'
        with lock.open('x'):
            try:
                train(args, config)
            finally:
                lock.unlink()
    final_evaluation(args, config)


if __name__ == '__main__':
    main()
