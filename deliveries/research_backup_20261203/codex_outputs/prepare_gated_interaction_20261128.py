"""从既有快测入口复制独立门控注意力包，不修改来源，不启动训练。"""
from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'lorentz_replace_quick_20261128'
DST = ROOT / 'gated_interaction_quick_20261128'


def main():
    """复制运行依赖并将唯一激活的研究因素切换为欧氏门控SDPA。"""
    DST.mkdir(exist_ok=False)
    for name in ('bundle', 'reference'):
        shutil.copytree(SRC / name, DST / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('run.py', 'benchmark_gpu.py', 'start.sh', 'expected_data.json',
                 'imp_branch.py', 'muon_optimizer.py', 'test_preparation.py', 'test_readout.py'):
        shutil.copy2(SRC / name, DST / name)
    model_path = DST / 'bundle/models/FECNet.py'
    model = model_path.read_text(encoding='utf-8')
    model = model.replace('lorentz_global', 'gated_global')
    model = model.replace('from lorentz_interaction import LorentzInteraction',
                          'from gated_interaction import GatedInteraction')
    model = model.replace('LorentzInteraction(self.feature_list[-1])',
                          'GatedInteraction(self.feature_list[-1])')
    model = model.replace('Lorentz replacement', 'Gated SDPA replacement')
    model_path.write_text(model, encoding='utf-8')
    run_path = DST / 'run.py'
    run = run_path.read_text(encoding='utf-8').replace('lorentz_replace', 'gated_interaction')
    run = run.replace('lorentz_global', 'gated_global')
    begin = run.index("    config['architecture'] = dict(")
    end = run.index("    if args.action == 'check':", begin)
    run = run[:begin] + """    config['architecture'] = dict(
        replacement='last-stage global fusion only', hidden=64, heads=4,
        fourier='both preserved', remote_g16=False, hgate=False, csa=False,
        snn=False, external_pretraining=False,
        attention='Euclidean SDPA with query-dependent elementwise sigmoid output gate',
        residual='Euclidean pre-norm block', gate_initial_logit=0.,
        loss='unchanged smoothed CE eps0.2')
""" + run[end:]
    run_path.write_text(run, encoding='utf-8')
    (DST / 'job.json').write_text(json.dumps(dict(job='gated_interaction',
        title='SECNet末阶段门控SDPA交互替换'), ensure_ascii=False, indent=2), encoding='utf-8')
    # 保留老模块源码仅供追溯；新模块由独立文件提供，不激活其他组件。


if __name__ == '__main__':
    main()
