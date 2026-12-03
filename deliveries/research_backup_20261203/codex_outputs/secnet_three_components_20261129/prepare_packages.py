"""从冻结基线生成三份独立单路SECNet包，不启动GPU或训练。"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT.parent
BASE = OUTPUTS / 'sdna_hgate_dual_quick_20261128'
SOURCES = {
    'derf.py': ('zlab-princeton/Derf', '2d068e910da7cd1938b3371f7132c42c6ea24e3d', 'ViT/dynamic_erf.py'),
    'diffattn.py': ('microsoft/unilm', '31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd', 'Diff-Transformer/multihead_diffattn.py'),
    'tslanet.py': ('emadeldeen24/TSLANet', 'ca0e88416d3ae49fd50e399c44ae94868378a94d', 'Classification/TSLANet_classification.py'),
}
TITLES = {'diffpool': '差分邻域聚合替换', 'derf': '末阶段局部Derf替换', 'asb': '末阶段自适应谱滤波'}


def digest(path: Path) -> str:
    """分块计算文件SHA256。"""
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def reference_sources() -> dict:
    """通过固定commit获取原源码，缓存本地，失败不伪造参考文件。"""
    target = ROOT / 'reference'
    target.mkdir(exist_ok=True)
    records = {}
    for name, (repo, commit, source) in SOURCES.items():
        dest = target / name
        if not dest.exists():
            url = f'https://api.github.com/repos/{repo}/contents/{source}?ref={commit}'
            req = urllib.request.Request(url, headers={'User-Agent': 'SECNet-research-delivery'})
            with urllib.request.urlopen(req, timeout=30) as response:
                value = json.load(response)
            dest.write_bytes(base64.b64decode(value['content']))
        records[name] = dict(repository=repo, commit=commit, source=source, sha256=digest(dest))
    return records


def model_factory() -> str:
    """返回单路构造逻辑；旧token/dual只保留继承测试兼容。"""
    return '''def make_model(job: str, tiny: bool = False):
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
    return install_component(model, job if job in ('diffpool', 'derf', 'asb') else 'off')


'''


def runner(variant: str) -> str:
    """复用已验收训练、评估与恢复流程，只替换构造和冻结身份。"""
    code = (BASE / 'run.py').read_text(encoding='utf-8')
    code = code.replace('SECNet双曲门控＋Linear SDNA独立快测', '单路SECNet独立组件快测')
    code = code.replace('import time\n', 'import time\nfrom components import component_diagnostics\n', 1)
    code = code.replace('peak_reserved=torch.cuda.max_memory_reserved())',
                        'peak_reserved=torch.cuda.max_memory_reserved(), diagnostics_last_train_batch=component_diagnostics(model))')
    code = code.replace('seconds=time.perf_counter() - start, gradients=gradients))',
                        'seconds=time.perf_counter() - start, gradients=gradients, diagnostics=component_diagnostics(model)))')
    code = code.replace("best=best, no_improve=no_improve, lr=scheduler.get_last_lr())",
                        "best=best, no_improve=no_improve, lr=scheduler.get_last_lr(), diagnostics_last_eval_batch=component_diagnostics(model))")
    start = code.index('def make_model('); end = code.index('def make_optimizer(', start)
    code = code[:start] + model_factory() + code[end:]
    start = code.index("    if json.loads((ROOT / 'job.json')", code.index('def main()'))
    end = code.index("    config = dict(", start)
    code = code[:start] + f"    if json.loads((ROOT / 'job.json').read_text(encoding='utf-8'))['job'] != '{variant}':\n        raise ValueError('Frozen component mismatch')\n" + code[end:]
    start = code.index("    config['architecture'] = dict(")
    end = code.index("    if args.action == 'check':", start)
    spec = dict(component=variant, stage='last' if variant != 'diffpool' else 'last neighborhood pool',
                snn=False, hgate=False, csa=False, g16=False, external_pretraining=False,
                scalar_pool_query='group mean' if variant == 'diffpool' else None,
                diff_head_dim=32 if variant == 'diffpool' else None,
                derf_bn_replacements=3 if variant == 'derf' else 0,
                asb_extra_init='zero; preserves initial original FFT' if variant == 'asb' else None,
                loss='unchanged smoothed CE eps0.2')
    code = code[:start] + f"    config['architecture'] = {spec!r}\n" + code[end:]
    anchor = "    if config['job'] == 'token':"
    idx = code.index(anchor, code.index('def smoke('))
    validation = '''    markers = {'diffpool': 'aggregation_list.2.q_proj.',
               'derf': 'bn_local_list.2.alpha',
               'asb': 'fft_temporal_list.2.complex_weight_high'}
    marker = markers.get(config['job'])
    if marker is not None:
        passed &= any(marker in name and norm > 0
                      for row in rows for name, norm in row['gradients'].items())
    if config['job'] == 'asb':
        passed &= any('threshold_param' in name and norm > 0
                      for row in rows for name, norm in row['gradients'].items())
'''
    code = code[:idx] + validation + code[idx:]
    return code.replace('SECNet双曲门控＋SDNA', '单路SECNet独立组件').replace(
        '"""正式任务固定双曲门控＋SDNA；旧任务仅供继承的CPU回归测试。"""', '')


def readme(variant: str) -> str:
    """输出完整操作命令与解释边界，不含账号或固定服务器路径。"""
    notes = {
        'diffpool': '只替换最后阶段的24邻居标量注意力汇总。两对Q/K产生两张softmax权重，相减后汇总原邻居特征，再做RMS尺度修正。Query来自组均值，V为原特征，不使用位置编码或因果掩码。这是DIFF机制的局部单查询适配，不是完整Transformer，也不能把语言任务消融当事件分类提点。',
        'derf': '只将最后阶段local MLP内部两个BN及其后的bn_local共三个BN替换为Derf：gamma*erf(alpha*x+shift)+beta。alpha=.5/shift=0/gamma=1/beta=0，均可学习。其他BN及两段FFT保留。论文主要替换LayerNorm，本实验是BN到Derf的迁移，不声称已证明BN统计是问题来源。',
        'asb': '只替换最后阶段fft_temporal_list中的滤波。保留原FFT轴和逐频率复权重，增加按样本频谱能量中位数归一得到的阈值掩码及复滤波权重。额外谱权重零初始化、阈值固定初值.5后学习；作者原版两套权重均随机初始化，因此本项为ASB启发的适配。高能量模式不等于高频或有用信息。阈值梯度沿用作者STE，是代理梯度，不是真实硬阈值导数。',
    }
    return f'''# 单路SECNet：{TITLES[variant]}

2026年11月29日。独立准备包，不添加SNN分支，不改变正在运行的两项实验。

## 改什么

{notes[variant]}

同一份基础SECNet先完整构造，再在独立CPU RNG上下文安装组件；共享参数初值和主随机流保留。选点/FPS/邻居预算、其余阶段、普通全局门控、max+mean读出和分类头保持。不开双曲门控、G16、CSA、PDSA或其他新组件。三项分开测，不叠加。不加载预训练或历史权重。

## 固定协议

百度单窗train3596/test934，10240点，原增强3后14384训练条目；seed42，AdamW lr.001/wd.0001，Cosine100，100轮上限、15轮raw无提升早停，EMA.999，FP32。默认batch8/累积4，有效batch32。环境沿用Python3.10+、CUDA Torch2.2+、NumPy、h5py，无新CUDA扩展。包不含数据、权重或环境。

新包只完成本地CPU验收。GPU10240点完整反传、显存及速度须在运行端验证，不能写成已通过。先测batch4/8/16并保留10%显存余量，正式训练前冻结批量。不因避免空转而自动启动。历史58.565等协议不同，不能直接相减认定组件收益；现有SDNA双分支也不是本项匹配对照。不自动新增基础组。

## 按顺序运行

以下绝对路径全部替换为实际路径，GPU只能用获准卡。三个目录都独立，不能拿别项smoke或checkpoint使用。

```bash
cd /实际解压目录/secnet_{variant}_quick_20261129
PY=/实际环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际新结果目录/{variant}_s42
GPU=0
$PY verify_cpu.py
$PY run.py check --data "$DATA" --output "$OUT" --batch 8
$PY benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
```

确定batch8通过后，使用已生成的同配置冒烟记录训练：

```bash
mkdir -p "$(dirname "$OUT")"
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 \\
  --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" \\
  > "$OUT.console.log" 2>&1 &
```

也可`bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8`，依次校验/冒烟/训练/最终评估；此命令会开始训练，本地未执行。若batch4，累积自动8；batch16，累积自动2。训练中途不要换batch。指定GPU忙则退出，不杀进程、不自动换卡；外部CUDA_VISIBLE_DEVICES须指向同一张卡。

## 恢复与评估

只从本次输出的last恢复，模型、优化器、调度器、RNG、EMA及早停计数一并恢复；代码、数据、GPU和batch身份必须一致。

```bash
$PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" \\
  --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```

保存best/last；结束后固定seed42评估best/last×raw/EMA，934条不丢尾batch，导出逐样本预测。回收manifest、metrics、evaluation、四份预测、权重、冒烟/测速和console日志。训练期间最高与固定种子复评分开，不仅报最高一次。

## 来源和核查

原论文、固定commit、作者源码及适配差异见references.json、reference/和研究说明.txt。source_manifest.json冻结运行源码、配置、数据预期SHA及参考文件；修改后必须重新生成清单、重新验收，不得仅改job伪装其他实验。源码中的旧IMP/Muon工具仅为继承回归测试保留，正式CLI只接受本目录单路任务，不会构造SNN。
'''


def main() -> None:
    """新增独立目录，拒绝覆盖，原准备包和在跑源码只读。"""
    refs = reference_sources()
    for variant in TITLES:
        dest = OUTPUTS / f'secnet_{variant}_quick_20261129'
        if dest.exists():
            raise FileExistsError(dest)
        shutil.copytree(BASE, dest, ignore=shutil.ignore_patterns(
            '__pycache__', 'runs', 'reference', 'sdna_vendor', 'sdna_branch.py',
            'test_sdna.py', 'verify_cpu.py', '*.log', '*.diff', 'cpu_test_results.json',
            'delivery_verification.json', 'preparation_stats.json', '发给运行方.txt', '给豆包.txt'))
        shutil.copytree(ROOT / 'reference', dest / 'reference')
        shutil.copy2(BASE / 'bundle/models/FECNet.py', dest / 'reference/FECNet_original.py')
        shutil.copy2(BASE / 'reference/FECNet_before_readout.py', dest / 'reference/FECNet_before_readout.py')
        for name in ('components.py', 'test_components.py'):
            shutil.copy2(ROOT / name, dest / name)
        (dest / 'run.py').write_text(runner(variant), encoding='utf-8')
        model_path = dest / 'bundle/models/FECNet.py'
        code = model_path.read_text(encoding='utf-8')
        old = '            att = self.aggregation_list[i](x)\n            x = torch.bmm(att.unsqueeze(1), x).squeeze(1)'
        new = '''            if getattr(self.aggregation_list[i], 'returns_features', False):
                x = self.aggregation_list[i](x)
            else:
                att = self.aggregation_list[i](x)
                x = torch.bmm(att.unsqueeze(1), x).squeeze(1)'''
        assert code.count(old) == 1
        model_path.write_text(code.replace(old, new), encoding='utf-8')
        (dest / 'job.json').write_text(json.dumps(dict(job=variant, title=TITLES[variant]), ensure_ascii=False, indent=2), encoding='utf-8')
        (dest / 'README.md').write_text(readme(variant), encoding='utf-8')
        record = dict(sources=refs, adaptation=TITLES[variant], external_pretraining=False,
                      baseline_bundle=str(BASE.name), gpu='NOT RUN', training='NOT RUN')
        (dest / 'references.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        shutil.copy2(ROOT / '研究说明.txt', dest / '研究说明.txt')
        shutil.copy2(ROOT / 'verify_cpu.py', dest / 'verify_cpu.py')
        (dest / 'source_manifest.json').unlink()
        files = {p.relative_to(dest).as_posix(): digest(p) for p in dest.rglob('*') if p.is_file()
                 and (p.suffix in ('.py', '.sh') or p.name in ('expected_data.json', 'job.json', 'references.json'))}
        (dest / 'source_manifest.json').write_text(json.dumps(files, indent=2), encoding='utf-8')
        print(dest, flush=True)


if __name__ == '__main__':
    main()
