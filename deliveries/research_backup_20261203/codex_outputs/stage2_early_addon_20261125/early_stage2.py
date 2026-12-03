"""提前Stage-2增量入口；依赖原交付包，不修改Stage-1或历史结果。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def sha256(path: Path) -> str:
    """流式计算文件SHA，避免读取完整数据集到内存。"""
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def validate_checkpoint(state: dict, epoch: int, fingerprint: str) -> None:
    """核对完成轮数、原数据清单和仅双曲门控配方，拒绝猜测配置。"""
    recipe = state.get('args', {})
    if state.get('epoch') != epoch - 1:
        raise ValueError('checkpoint轮数不符：请按实际best轮数重新显式指定')
    if not recipe.get('hyperbolic_gate') or recipe.get('remote_g16'):
        raise ValueError('必须为单独双曲门控，不允许G16')
    if recipe.get('ema') != 0 or recipe.get('num_point') != 10240:
        raise ValueError('需要raw、无EMA、10240点配方')
    if state.get('data_fingerprint') != fingerprint:
        raise ValueError('checkpoint与当前数据清单不符')


def snapshot(source: Path, target: Path) -> str:
    """复制训练中的best为独立快照，前后SHA不一致立即停止。"""
    expected = sha256(source)
    with source.open('rb') as inp, target.open('xb') as out:
        shutil.copyfileobj(inp, out)
        out.flush()
        os.fsync(out.fileno())
    if sha256(source) != expected or sha256(target) != expected:
        raise ValueError('复制期间best发生变化，请换新输出目录重试')
    return expected


def configure(args: argparse.Namespace):
    """载入原交付依赖；不改源码及manifest，返回原Stage-2模块。"""
    sys.path.insert(0, str(args.delivery.resolve()))
    import stage2_pipeline as pipeline
    from common import verify_frozen
    verify_frozen()
    return pipeline


def extract(args: argparse.Namespace, pipeline) -> None:
    """冻结提前权重，沿用原窗口提取路径，输出显式来源记录。"""
    args.out.mkdir(parents=True, exist_ok=False)
    saved = args.out / 'stage1_snapshot.pth'
    fingerprint = snapshot(args.stage1, saved)
    state = pipeline.load_checkpoint(saved)
    data_hash = sha256(args.data / 'dataset_manifest.json')
    validate_checkpoint(state, args.expected_epoch, data_hash)

    def early_backbone(path: Path):
        """严格加载冻结raw骨干，仅放宽150轮限制，不放宽权重匹配。"""
        if path != saved or sha256(path) != fingerprint:
            raise ValueError('快照发生变化')
        model = pipeline.build_model()
        model.load_state_dict(state['net'], strict=True)
        return model.eval().requires_grad_(False).cuda()

    pipeline.backbone = early_backbone
    output = args.out
    args.stage1, args.out = saved, output / 'features'
    pipeline.extract(args)
    report = dict(protocol='early_stage2_not_final_150ep',
                  completed_epoch=args.expected_epoch,
                  stage1_sha256=fingerprint, data_manifest_sha256=data_hash,
                  reported_best=state.get('best_test_acc'),
                  delivery_stage2_sha256=sha256(args.delivery / 'stage2_pipeline.py'),
                  addon_sha256=sha256(Path(__file__)))
    (output / 'early_source.json').write_text(json.dumps(report, indent=2))


def smoke(args: argparse.Namespace, pipeline) -> None:
    """真实H5前向及独立头反传；只验证可运行，不作为三窗效果证据。"""
    import torch
    args.out.mkdir(parents=True, exist_ok=False)
    saved = args.out / 'stage1_snapshot.pth'
    fingerprint = snapshot(args.stage1, saved)
    state = pipeline.load_checkpoint(saved)
    validate_checkpoint(state, args.expected_epoch,
                        sha256(args.data / 'dataset_manifest.json'))
    pipeline.inspect_data(args.data)
    model = pipeline.build_model().eval().requires_grad_(False).cuda()
    model.load_state_dict(state['net'], strict=True)
    dataset = pipeline.EventH5(args.data / 'train.h5')
    loader = pipeline.DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    x, y, _ = next(iter(loader))
    feature = {}
    hook = model.classifier.register_forward_pre_hook(
        lambda _, inp: feature.update(x=inp[0].detach()))
    with torch.no_grad():
        logits = model(x.cuda())
    hook.remove()
    if not torch.isfinite(logits).all() or feature['x'].shape != (4, 1080):
        raise ValueError('骨干输出异常')
    head = pipeline.ThreeWindowHead().cuda().train()
    windows = feature['x'].unsqueeze(1).expand(-1, 3, -1)
    loss = torch.nn.functional.cross_entropy(head(windows), y.cuda())
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                      for p in head.parameters()):
        raise ValueError('头的反传异常')
    pipeline.dump_json(args.out / 'smoke.json', dict(passed=True,
        stage1_sha256=fingerprint, head_loss=float(loss),
        note='三窗复制仅为形状冒烟；真实窗口配对必须在extract/train验收'))


def main() -> None:
    """分开提取、训练、评估；无默认GPU，不自动占用Stage-1训练卡。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['smoke', 'extract', 'train', 'evaluate'])
    parser.add_argument('--delivery', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--stage1', type=Path)
    parser.add_argument('--expected-epoch', type=int, default=36)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--head', type=Path)
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):
        parser.error('请显式设置获准且空闲的CUDA_VISIBLE_DEVICES')
    pipeline = configure(args)
    pipeline.seed_all(42)
    if args.action in ('smoke', 'extract'):
        if args.data is None or args.stage1 is None:
            parser.error('extract需要--data和--stage1')
        (smoke if args.action == 'smoke' else extract)(args, pipeline)
    elif args.action == 'train':
        if args.features is None:
            parser.error('train需要--features')
        pipeline.train_head(args)
    else:
        if args.features is None or args.head is None:
            parser.error('evaluate需要--features和--head')
        args.out.mkdir(parents=True, exist_ok=False)
        state = pipeline.load_checkpoint(args.head)
        if state['epoch'] != 99 or state['source_sha256'] != sha256(args.features / 'source.json'):
            raise ValueError('必须为相同特征来源的100轮last头')
        model = pipeline.ThreeWindowHead().cuda()
        model.load_state_dict(state['net'], strict=True)
        x, y, _ = pipeline.grouped_features(args.features / 'test.h5', False)
        pipeline.dump_json(args.out / 'test.json', pipeline.head_evaluate(model, x, y))


if __name__ == '__main__':
    main()
