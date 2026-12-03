"""只创建两项独立交付，不修改来源包，不启动GPU。"""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
SOURCE = OUT / 'lorentz_replace_quick_20261128'
FULL_SOURCE = OUT.parent / 'secnet-hyperbolic/deliveries/hgate_full_offline'


def put(path, text):
    """写入新的交付文本，统一UTF8。"""
    path.write_text(text, encoding='utf-8')


def quick():
    """保留全部门控，新增明确串联路径。"""
    p = OUT / 'imp_hgate_lorentz_quick_20261130'
    shutil.copytree(SOURCE, p, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
        '__pycache__', 'runs', '*.log', 'cpu_test_results.json',
        'delivery_verification.json', 'package_sha256.json'))
    model = p / 'bundle/models/FECNet.py'
    s = model.read_text(encoding='utf-8')
    s = s.replace("use_hyperbolic_gate or use_fca_gate or use_hyperbolic_fusion or use_cross_space_attention", "use_fca_gate or use_hyperbolic_fusion or use_cross_space_attention")
    s = s.replace('x = self.lorentz_global(x_local)',
                  'x = self.lorentz_global(self.hyper_gates[i](x_local, x) if self.use_hyperbolic_gate else x_local)')
    put(model, s)
    s = (p / 'run.py').read_text(encoding='utf-8')
    s = s.replace("if job == 'lorentz_replace':", "if job in ('lorentz_replace', 'imp_hgate_lorentz'):")
    s = s.replace("    if tiny:\n", "    if job == 'imp_hgate_lorentz':\n        kwargs['use_hyperbolic_gate'] = True\n    if tiny:\n", 1)
    s = s.replace("if job == 'dual':", "if job in ('dual', 'imp_hgate_lorentz'):")
    # 所有三路参数梯度均需在五步冒烟中实际出现。
    needle="    write_json(args.output, dict(passed=bool(passed)"
    pos=s.index(needle)
    s=s[:pos]+"    if config['job'] == 'imp_hgate_lorentz':\n        for prefix in ('secnet.hyper_gates.0.', 'secnet.hyper_gates.1.', 'secnet.hyper_gates.2.', 'secnet.lorentz_global.', 'snn.', 'fusion_head.'):\n            passed &= any(name.startswith(prefix) and norm > 0 for row in rows for name, norm in row['gradients'].items())\n"+s[pos:]
    put(p/'run.py',s)
    put(p/'job.json',json.dumps(dict(job='imp_hgate_lorentz'),indent=2))
    shutil.copy2(ROOT/'experiment_plan.txt',p/'experiment_plan.txt')
    return p


def full():
    """沿用已交付的完整数据/DDP/续训管线，仅更换为原IMP双路。"""
    p=OUT/'imp_dual_full_20261130'
    shutil.copytree(FULL_SOURCE,p,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','tests','*.log','delivery_status.json','source_manifest.json'))
    # 用原轻量包同源骨干与IMP代码，不使用融合包改动。
    shutil.copytree(SOURCE/'bundle',p/'frozen',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(SOURCE/'imp_branch.py',p/'imp_branch.py')
    f=p/'common.py';s=f.read_text(encoding='utf-8').replace('              hyperbolic_gate=True,','              hyperbolic_gate=False, imp_dual=True,')
    a=s.index('    kwargs = dict(use_hyperbolic_gate=True)');b=s.index('\n\ndef classification_loss',a)
    s=s[:a]+'''    kwargs = dict(use_hyperbolic_gate=False)
    if small:
        kwargs['group_number'] = [96, 48, 24, 12]
    from imp_branch import DualBranch
    model = DualBranch(FECNet(num_classes=101, **kwargs), size=16 if small else 128,
                       widths=(4,8,12,16) if small else (64,128,256,512))
    return torch.nn.SyncBatchNorm.convert_sync_batchnorm(model) if sync_bn else model
'''+s[b:]
    put(f,s)
    f=p/'train_ddp.py';s=f.read_text(encoding='utf-8')
    s=s.replace('loss = classification_loss(logits, labels)',
                "sequence = model.module.temporal_logits\n            loss = classification_loss(sequence.flatten(0,1), labels.repeat(sequence.shape[0]))")
    a=s.index('    for i, gate in enumerate(model.hyper_gates):');b=s.index('\n\n@torch.no_grad()',a)
    s=s[:a]+'''    for prefix in ('secnet.', 'snn.', 'fusion_head.'):
        gradients=[v.grad for n,v in model.named_parameters() if n.startswith(prefix) and v.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(g.abs().sum()>0 for g in gradients):
            raise RuntimeError('无有效梯度: '+prefix)
'''+s[b:]
    s=s.replace("architecture='frozen_hgate_syncbn'","architecture='imp_dual_syncbn'")
    put(f,s)
    f=p/'stage2_pipeline.py';s=f.read_text(encoding='utf-8').replace('1080','512')
    s=s.replace("not args['hyperbolic_gate']", "not args.get('imp_dual', False) or args['hyperbolic_gate']")
    s=s.replace("model.classifier.register_forward_pre_hook(lambda _, inp: feature.update(x=inp[0].detach()))",
                "model.fusion_head.register_forward_pre_hook(lambda _, inp: feature.update(x=inp[0].detach().mean(0)))")
    put(f,s)
    shutil.copy2(ROOT/'experiment_plan.txt',p/'experiment_plan.txt')
    return p


def freeze(p,full_package=False):
    """覆盖运行源码与配置，供GPU预检查及断点续训验证。"""
    files={}
    for f in p.rglob('*'):
        if f.is_file() and f.suffix in ('.py','.sh','.json') and f.name not in ('source_manifest.json','package_sha256.json','cpu_results.json','delivery_verification.json','full_cpu.json'):
            h=hashlib.sha256(f.read_bytes()).hexdigest()
            files[f.relative_to(p).as_posix()]={'sha256':h} if full_package else h
    put(p/'source_manifest.json',json.dumps(files,indent=2))


if __name__=='__main__':
    a=quick();b=full();freeze(a);freeze(b,True)
    print(a);print(b)
