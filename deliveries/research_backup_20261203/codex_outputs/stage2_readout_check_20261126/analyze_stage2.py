"""只读比较三窗读出：使用已有特征和权重，CPU运行，不重训或修改历史。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
import torch


def sha256(path: Path) -> str:
    """计算输入文件SHA256，保存结果来源。"""
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def group_windows(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """严格按mark和window组装测试三窗，拒绝重复、缺格及类别冲突。"""
    with h5py.File(path, 'r') as source:
        required = {'feat', 'label', 'mark', 'window', 'variant'}
        if not required.issubset(source):
            raise ValueError('测试特征缺字段：' + str(required - set(source)))
        f = source['feat'][:]
        fields = [source[k][:].reshape(-1) for k in ('label', 'mark', 'window', 'variant')]
    labels, marks, windows, variants = fields
    if f.ndim != 2 or f.shape[1] != 1080 or any(len(a) != len(f) for a in fields):
        raise ValueError('特征应为[N,1080]且字段长度一致')
    if not np.isfinite(f).all() or not np.isin(labels, np.arange(101)).all():
        raise ValueError('特征非有限值或标签越界')
    if not np.isin(windows, [0, 1, 2]).all() or np.any(variants != 0):
        raise ValueError('测试必须为三个显式窗口且无增强变体')
    output, target, ids = [], [], []
    for mark in np.unique(marks):
        positions = np.flatnonzero(marks == mark)
        if len(positions) != 3 or set(windows[positions].tolist()) != {0, 1, 2}:
            raise ValueError(f'mark={mark}缺窗或重复窗，拒绝静默丢样本')
        ordered = positions[np.argsort(windows[positions])]
        if len(set(labels[ordered].tolist())) != 1:
            raise ValueError(f'mark={mark}类别冲突')
        output.append(f[ordered])
        target.append(int(labels[ordered[0]]))
        ids.append(mark)
    if not output:
        raise ValueError('没有测试记录')
    return np.stack(output), np.asarray(target), np.asarray(ids)


def mcnemar(first: np.ndarray, second: np.ndarray, labels: np.ndarray) -> dict:
    """精确双侧McNemar；同一记录配对，不把三窗当独立样本。"""
    a, b = first == labels, second == labels
    wins = int((a & ~b).sum())
    losses = int((~a & b).sum())
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (1 << n)) if n else 1.
    return dict(first_only_correct=wins, second_only_correct=losses,
                exact_two_sided_p=p, exploratory=True)


def paired_interval(first: np.ndarray, second: np.ndarray, labels: np.ndarray) -> list:
    """固定2000次seed42记录级配对bootstrap，区间单位为百分点。"""
    delta = (first == labels).astype(float) - (second == labels).astype(float)
    rng = np.random.default_rng(42)
    values = [100 * delta[rng.integers(0, len(delta), len(delta))].mean()
              for _ in range(2000)]
    return np.quantile(values, [.025, .975]).tolist()


def infer(model: torch.nn.Module, values: np.ndarray, batch: int) -> np.ndarray:
    """CPU批量推理，关闭dropout和BN更新，并检查数值。"""
    model.eval().requires_grad_(False)
    results = []
    with torch.no_grad():
        for start in range(0, len(values), batch):
            tensor = torch.from_numpy(values[start:start + batch]).float()
            logits = model(tensor)
            if not torch.isfinite(logits).all():
                raise ValueError('推理logits非有限值')
            results.append(logits.numpy())
    return np.concatenate(results)


def load_models(args: argparse.Namespace, source: dict):
    """从原交付严格恢复骨干分类器和本次100轮last融合头。"""
    sys.path.insert(0, str(args.delivery.resolve()))
    import common
    from stage2_pipeline import ThreeWindowHead
    common.verify_frozen()
    state = torch.load(args.stage1, map_location='cpu', weights_only=False)
    recipe = state.get('args', {})
    if not recipe.get('hyperbolic_gate') or recipe.get('remote_g16') or recipe.get('ema') != 0:
        raise ValueError('不是已约定的raw单独双曲门控骨干')
    if sha256(args.stage1) != source['stage1_sha256']:
        raise ValueError('骨干与提取特征的快照不一致，不能用当前覆盖后的best')
    model = common.build_model()
    model.load_state_dict(state['net'], strict=True)
    classifier = model.classifier.cpu()
    head_state = torch.load(args.head, map_location='cpu', weights_only=False)
    if head_state.get('source_sha256') != sha256(args.features / 'source.json'):
        raise ValueError('融合头与特征来源不一致')
    if head_state.get('epoch') != 99:
        raise ValueError('本次只评估已完成100轮的last融合头')
    head = ThreeWindowHead()
    head.load_state_dict(head_state['net'], strict=True)
    return classifier, head, int(state['epoch']) + 1


def predictions(classifier, head, features: np.ndarray, batch: int) -> tuple:
    """同批记录比较三个单窗、概率均值和现有融合，不搜索权重。"""
    count = len(features)
    logits = infer(classifier, features.reshape(-1, 1080), batch).reshape(count, 3, 101)
    probability = torch.from_numpy(logits).softmax(-1).numpy().mean(axis=1)
    result = {f'window_{w}': logits[:, w].argmax(-1) for w in range(3)}
    result['probability_mean'] = probability.argmax(-1)
    result['learned_head'] = infer(head, features, batch).argmax(-1)
    return result, logits


def save_results(args, pred: dict, labels, ids, logits, provenance) -> None:
    """保存数值、逐记录预测和短报告，不自动挑选测试最好方案用于部署。"""
    scores = {k: dict(correct=int((v == labels).sum()), total=len(labels),
                      accuracy=100 * float((v == labels).mean())) for k, v in pred.items()}
    paired = {k: dict(mcnemar(v, pred['learned_head'], labels),
                      delta_pp=scores[k]['accuracy'] - scores['learned_head']['accuracy'],
                      paired_bootstrap_95_pp=paired_interval(v, pred['learned_head'], labels))
              for k, v in pred.items() if k != 'learned_head'}
    window_correct = np.stack([pred[f'window_{w}'] == labels for w in range(3)], axis=1)
    summary = dict(scores=scores, versus_learned_head=paired, provenance=provenance,
                   oracle_any_window_correct=int(window_correct.any(1).sum()),
                   oracle_warning='使用真标签的诊断上限，不是可部署结果',
                   bootstrap=dict(repeats=2000, seed=42, unit='original_record'),
                   tests='探索性比较，未校正多重检验，不据测试集反复调参')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (args.out / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['mark', 'label', *pred])
        writer.writerows(zip(ids, labels, *pred.values()))
    np.savez_compressed(args.out / 'predictions.npz', mark=ids, labels=labels,
                        window_logits=logits, **pred)
    lines = ['# 三窗读出对照', '', '| 方法 | 正确/记录数 | 准确率 |', '|---|---:|---:|']
    lines += [f'| {k} | {v["correct"]}/{v["total"]} | {v["accuracy"]:.3f}% |'
              for k, v in scores.items()]
    lines += ['', '全部方法使用同一批原始记录。不是重训结果。',
              '概率平均与融合头的差异不能单独证明骨干或融合机制的因果作用。',
              '本轮只做冻结方案诊断，不用测试结果反复调整融合权重。']
    (args.out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(scores, indent=2), flush=True)


def main() -> None:
    """指定已有交付、特征、权重和新输出目录；全程CPU不占GPU。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('delivery', 'features', 'stage1', 'head', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--expected-records', type=int, default=1742)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1 or args.expected_records < 1:
        parser.error('批次、线程和预期记录数须为正')
    if args.out.exists():
        raise FileExistsError('请使用新的输出目录，不覆盖历史结果')
    torch.set_num_threads(args.threads)
    source = json.loads((args.features / 'source.json').read_text(encoding='utf-8'))
    features, labels, ids = group_windows(args.features / 'test.h5')
    if len(labels) != args.expected_records:
        raise ValueError('测试记录数与预先约定不符，先核查数据')
    inputs = [args.stage1, args.head, args.features / 'source.json', args.features / 'test.h5']
    hashes = {str(p.resolve()): sha256(p) for p in inputs}
    classifier, head, epoch = load_models(args, source)
    pred, logits = predictions(classifier, head, features, args.batch)
    if any(sha256(p) != hashes[str(p.resolve())] for p in inputs):
        raise ValueError('分析期间输入文件发生变化')
    args.out.mkdir(parents=True, exist_ok=False)
    provenance = dict(stage1_completed_epoch=epoch, input_sha256=hashes,
                      script_sha256=sha256(Path(__file__)), device='cpu', no_training=True,
                      features_reused=True, inference_batch=args.batch)
    save_results(args, pred, labels, ids, logits, provenance)


if __name__ == '__main__':
    main()
