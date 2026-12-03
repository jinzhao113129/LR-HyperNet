"""在第一批三组件之外生成第二批独立SECNet包，不启动训练。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT.parent
BASE = OUTPUTS / 'secnet_diffpool_quick_20261129'
TITLES = {'ece': '事件坐标嵌入替换', 'acpe': '各向异性局部结构编码', 'attenfeed': '末阶段AttenFeed替换'}


def sha(path: Path) -> str:
    """计算源码校验值。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runner(variant: str) -> str:
    """沿用第一批训练/恢复/评估流程，冻结新任务身份与梯度门槛。"""
    code = (BASE / 'run.py').read_text(encoding='utf-8')
    code = code.replace("('diffpool', 'derf', 'asb')", "('ece', 'acpe', 'attenfeed')")
    code = code.replace("['job'] != 'diffpool'", f"['job'] != '{variant}'")
    start = code.index("    config['architecture'] = ")
    end = code.index("    if args.action == 'check':", start)
    config = dict(component=variant, snn=False, hgate=False, csa=False, g16=False,
                  external_pretraining=False, raw_input='t,x,y,p; same augmented points',
                  ece_order='5-bit Morton x32/y32/t16; canonical within-cell order' if variant == 'ece' else None,
                  acpe_grid=[32, 32, 16] if variant == 'acpe' else None,
                  acpe_duplicate_policy='mean for convolution, return all original points' if variant == 'acpe' else None,
                  attenfeed_heads=4 if variant == 'attenfeed' else None,
                  attenfeed_hidden=136 if variant == 'attenfeed' else None,
                  fft='both preserved; no reordering of downstream point stream',
                  loss='unchanged smoothed CE eps0.2')
    code = code[:start] + f"    config['architecture'] = {config!r}\n" + code[end:]
    start = code.index('    markers = {', code.index('def smoke('))
    end = code.index("    if config['job'] == 'token':", start)
    checks = '''    markers = {
        'ece': ['embed_dim.stem_xyz.0.', 'embed_dim.stem_rel.0.', 'embed_dim.fuse_gate.0.'],
        'acpe': ['embed_dim.encoder.spatial_conv.weight', 'embed_dim.encoder.temporal_conv.weight',
                 'embed_dim.encoder.gate.0.'],
        'attenfeed': ['conv_list.2.q_proj.', 'conv_list.2.v_proj.']}
    for marker in markers.get(config['job'], []):
        passed &= any(marker in name and norm > 0
                      for row in rows for name, norm in row['gradients'].items())
'''
    return code[:start] + checks + code[end:]


def readme(variant: str) -> str:
    """输出每项专用的协议、论文说明、完整命令与交付边界。"""
    descriptions = {
        'ece': '替换输入embed_dim。三个卷积分支分别处理x/y/t、x/y/二值极性及相邻dt/极性乘积/连续性，再门控融合，输出仍64维。嵌入内部用固定Morton序，之后逆排序恢复原点位置；后续点流顺序不变。保留原10240点，不重建数据。',
        'acpe': '在原输入嵌入后接一个64维ACPE。空间3×3×1和时间1×1×5卷积分开，再逐通道softmax融合、投影/LN和残差。纯Torch占用单元卷积，内部使用x32/y32/t16格查邻接，同格均值用于卷积，再回映到全部原点；不换成体素骨干，不依赖spconv。',
        'attenfeed': '替换最后阶段conv_list[-1]。输入LN后产生4头/总136维QKV；V投影后先GELU，再做softmax注意力汇总和输出投影，保留原local模块的残差及末端GELU。原外部bn_local、普通全局门控、两段FFT及读出保留。',
    }
    paper = ('PointEvent，2026年预印本：https://arxiv.org/abs/2609.20066 。ECE和ACPE是同一篇论文的两个独立组件；原文是事件级检测删除消融，不是我们分类任务的预计增益。'
             if variant != 'attenfeed' else 'On the Necessity of Attention–FFN Split in Vision Transformers，2026年预印本：https://arxiv.org/abs/2610.10303 。按式4独立实现，未确认官方代码。原文部分大幅增益对照是去掉FFN的xViT，不能误写成对完整ViT的增益。')
    return f'''# 单路SECNet第二批：{TITLES[variant]}

日期：2026年11月29日。此包是差分聚合/Derf/ASB之外的新实验。不是SNN分支组件，也不与第一批组件叠加。

## 原理与位置

{descriptions[variant]}

{paper}

原公式、固定源码commit、关键适配和风险见“选择与冻结方案.txt”及references.json。ECE原作者代码是3分支、3C融合；二值极性乘积只反映两个正事件，Morton序下dt不是严格因果年龄。ACPE的量化尺度/同格均值/原点回映是本项目适配，不宣称原spconv CUDA逐位复现。AttenFeed的低秩宽度及原残差外壳是适配，不是完整uViT。

## 数据与训练

只用现有N-Caltech101百度单窗train3596/test934、10240×4，极性±1；增强3后14384训练条目，两段FFT不改。seed42，AdamW lr.001/wd.0001，Cosine100，100轮上限、15轮raw无提升早停，EMA.999，FP32。默认batch8/累积4，有效batch32；不加载旧权重或外部预训练。不启用SNN、双曲门控、G16、CSA或第一批三组件。

复用Linux Python3.10+、CUDA版Torch2.2+、NumPy、h5py。无新CUDA扩展、无网络依赖。包不含H5、权重或环境。现有数据SHA在expected_data.json冻结。不要用CIFAR、全量或TORE派生数据。

## 依次检查与测速

所有路径替换成实际绝对路径；GPU只能用获准的空闲卡，不改当前作业。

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

测速依次测batch4/8/16的真实10240点五步前反向，核对新模块梯度、有限值、显存和吞吐；保留10%显存余量。失败不启动训练。指定GPU忙则退出，不kill或自动换卡；外部CUDA_VISIBLE_DEVICES须指向同一张卡。

## 冻结batch后训练

例如batch8通过：

```bash
mkdir -p "$(dirname "$OUT")"
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 \\
  --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" \\
  > "$OUT.console.log" 2>&1 &
```

也可`bash start.sh "$DATA" "$OUT" "$GPU" "$PY" 8`串联检查/冒烟/训练/最终评估；该命令会训练，本地未运行。batch4自动累积8、batch16累积2；正式训练前选定，中途不改。三个包各用新结果目录，不能共享smoke或checkpoint。

## 恢复与最终评估

```bash
$PY run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" \\
  --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
$PY run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```

只从本目录last恢复；严格核对代码/数据/GPU/batch身份，恢复模型、优化器、调度、EMA、早停和RNG。保存best/last，最终固定seed42评估raw/EMA四种组合，934条不丢尾batch，导出逐样本logits/预测/标签/mark。回收metrics、manifest、evaluation、四份预测、权重和冒烟/测速/console日志。

机制诊断分别记录ECE门控与零dt比例、ACPE单元合并率与空间门控、AttenFeed熵。训练/验证诊断标为最近batch，不冒充全轮统计。历史58.565等分数及当前双分支都不是自动匹配对照，不自行重跑用户取消的基础组。单种子只作筛选，若有效再补多种子。

## 验收边界

GPU完整10240点反传/显存/速度及训练准确率需要运行端实测，CPU通过不能写成GPU通过。源码SHA涵盖运行、配置、数据预期和参考文件；修改代码后需重新生成清单并验收。旧IMP/Muon工具仅用于继承回归，正式CLI只接受本包单路任务。
'''


def main() -> None:
    """只创建三份新目录；已存在就退出，避免覆盖任何运行包。"""
    for variant in TITLES:
        dest = OUTPUTS / f'secnet_{variant}_quick_20261129'
        if dest.exists(): raise FileExistsError(dest)
        shutil.copytree(BASE, dest, ignore=shutil.ignore_patterns(
            '__pycache__', 'runs', 'reference', '*.log', 'cpu_test_results.json',
            'delivery_verification.json', 'package_sha256.json', '研究说明.txt'))
        shutil.copytree(ROOT / 'reference', dest / 'reference')
        for name in ('FECNet_original.py', 'FECNet_before_readout.py'):
            shutil.copy2(BASE / 'reference' / name, dest / 'reference' / name)
        for name in ('components.py', 'test_components.py', 'references.json', '选择与冻结方案.txt'):
            shutil.copy2(ROOT / name, dest / name)
        (dest / 'run.py').write_text(runner(variant), encoding='utf-8')
        (dest / 'README.md').write_text(readme(variant), encoding='utf-8')
        (dest / 'job.json').write_text(json.dumps(dict(job=variant, title=TITLES[variant]), ensure_ascii=False, indent=2), encoding='utf-8')
        files = {p.relative_to(dest).as_posix(): sha(p) for p in dest.rglob('*') if p.is_file()
                 and (p.suffix in ('.py', '.sh') or p.name in ('job.json', 'expected_data.json', 'references.json'))}
        (dest / 'source_manifest.json').write_text(json.dumps(files, indent=2), encoding='utf-8')
        print(dest, flush=True)


if __name__ == '__main__':
    main()
