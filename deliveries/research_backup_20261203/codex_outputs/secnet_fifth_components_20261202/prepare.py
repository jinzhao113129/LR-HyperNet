"""只生成新快测副本，不改原包或训练任务。"""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
SPECS = {
    'hypangle': ('双曲角度分类头', '分类器最后一层',
        'https://proceedings.mlr.press/v258/fonio25a.html',
        'HPEC，AISTATS 2025；只借鉴双曲外角，不复制完整锥损失和Backclip训练。'),
    'dualnorm': ('PointNorm双向特征归一化', '最后阶段分组后的学习特征',
        'https://arxiv.org/abs/2207.06324',
        'PointNorm，IJCNN 2023 Oral；不是2025/2026新论文。只迁移LMGS双向归一化。'),
    'pointmil': ('PointMIL合取证据读出', '最后全局读出及分类头',
        'https://sentinal4d.github.io/PointMIL/',
        'PointMIL，ICCV 2025；采用非线性合取读出，无新位置编码或上下文KNN。'),
}


def sha(path):
    """计算源码文件SHA，不包含数据或权重。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_readme(job, spec):
    """生成可直接运行的完整操作说明及结果边界。"""
    title, location, url, boundary = spec
    name = f'secnet_{job}_quick_20261203'
    return f'''# {title}独立快测

问题：保留SECNet两段傅里叶，在{location}只替换这一项，是否能改善轻量分类？
论文：{url}
边界：{boundary}
详细公式、原文方法、历史去重和风险见problem_eval.txt。三个新包彼此不叠加，不加SNN、门控、Lorentz、G16或CSA，不加载预训练。

## 环境与数据
复用Linux Python3.10+、CUDA Torch2.2+、NumPy、h5py，无新CUDA扩展、geoopt或网络下载。
数据只用现有train3596/test934、10240×4的轻量H5，SHA见expected_data.json。不是全量、CIFAR或TORE缓存；压缩包不含数据、权重和环境。
seed42；增强3后14384训练条目；AdamW lr0.001/wd0.0001；Cosine100；上限100轮；Raw连续15轮无提升早停；EMA0.999；FP32；有效batch32。
默认batch8/累积4，batch4/累积8或batch16/累积2需测速后冻结，中途不改。只用获准的空闲GPU，不杀进程、不改其他实验。

## 检查与测速
将下面路径换成实际绝对路径，OUT必须是新目录。
```bash
cd /实际解压目录/{name}
PY=/实际环境/bin/python
DATA=/实际轻量H5目录
OUT=/实际结果目录/{job}_s42
GPU=0
"$PY" verify_cpu.py
"$PY" run.py check --data "$DATA" --output "$OUT" --batch 8
"$PY" benchmark_gpu.py --data "$DATA" --gpu "$GPU" --output "$OUT.benchmark"
```
依次测速4/8/16，每次为真实10240点五步前反向。检查新增参数非零梯度、有限值、吞吐和至少10%显存余量。全失败不训练。指定卡忙则退出，CUDA_VISIBLE_DEVICES如已设置须与GPU一致。

## 启动与恢复
以batch8通过为例：
```bash
mkdir -p "$(dirname "$OUT")"
nohup "$PY" -u run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" > "$OUT.console.log" 2>&1 &
```
训练结束自动评估best/last×Raw/EMA，输出934条逐样本预测与evaluation.json，不丢尾batch。
恢复只能用同一OUT的last.pth，不能加载旧实验或另一个包的权重：
```bash
"$PY" run.py train --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT" --smoke "$OUT.benchmark/batch8.smoke.json" --resume "$OUT/last.pth"
"$PY" run.py evaluate --data "$DATA" --gpu "$GPU" --batch 8 --output "$OUT"
```
支持模型、优化器、调度器、EMA、早停计数及RNG恢复，按epoch边界恢复；不是中断batch精确重放。已达到早停或100轮的checkpoint只补评，不额外训练。
回收metrics.jsonl、manifest.json、evaluation.json、四份预测、best/last权重、CPU和GPU验收日志。

## 当前验收
CPU测试和完整尺寸CPU前向以本包验证报告为准。GPU五步、显存、吞吐和准确率尚未实测，不能把CPU通过写成GPU通过。继承IMP/Muon/Token文件仅供回归，正式CLI只允许本包冻结任务。历史分数、双分支结果不自动作为匹配单组件基线。
'''


def prepare():
    """解压冻结模板，安装新组件及测试，重建来源清单。"""
    for job, spec in SPECS.items():
        target = OUT / f'secnet_{job}_quick_20261203'
        target.mkdir(exist_ok=False)
        with zipfile.ZipFile(OUT / 'secnet_php_quick_20261201.zip') as archive:
            prefix = 'secnet_php_quick_20261201/'
            for item in archive.infolist():
                relative = item.filename.removeprefix(prefix)
                if not relative or item.is_dir():
                    continue
                if relative.startswith('reference/') and relative not in (
                    'reference/FECNet_original.py', 'reference/FECNet_before_readout.py'):
                    continue
                if relative in ('cpu_test_results.json','cpu_test.log','delivery_verification.json',
                    'package_sha256.json','fdconv_operator.py') or relative.startswith('reference/fdconv'):
                    continue
                path = target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(item))
        for name in ('components.py','test_components.py','problem_eval.txt','references.json'):
            shutil.copy2(ROOT / name, target / name)
        for path in (ROOT / 'reference').glob('*'):
            if path.is_file():
                shutil.copy2(path, target / 'reference' / path.name)
        source = (target/'run.py').read_text(encoding='utf-8')
        source = source.replace("('trendcal', 'php', 'fdpoint')", "('hypangle', 'dualnorm', 'pointmil')")
        source = source.replace("!= 'php':", f"!= '{job}':")
        source = source.replace("'Frozen component mismatch'", "'Frozen fifth-batch component mismatch'")
        start = source.index("    config['architecture'] = ")
        end = source.index("\n    if args.action == 'check':", start)
        source = source[:start] + f"    config['architecture'] = dict(component='{job}', snn=False, hgate=False, csa=False, g16=False, external_pretraining=False, fft='both preserved', specification=sha256(ROOT / 'problem_eval.txt'), loss='unchanged smoothed CE eps0.2')" + source[end:]
        start = source.index('    markers = ')
        end = source.index('\n    for marker in', start)
        source = source[:start] + "    markers = {'hypangle':['classifier.5.projection.weight'], 'dualnorm':['local_grouper_list.2.normalizer.neighbor_scale','local_grouper_list.2.normalizer.anchor_scale'], 'pointmil':['global_readout.attention.0.weight','global_readout.classifier.0.weight']}" + source[end:]
        source = source.replace('    for epoch in range(start, 100):', '    if no_improve >= 15:\n        return\n    for epoch in range(start, 100):')
        (target/'run.py').write_text(source, encoding='utf-8')
        (target/'README.md').write_text(make_readme(job,spec), encoding='utf-8')
        (target/'job.json').write_text(json.dumps(dict(job=job,title=spec[0]),ensure_ascii=False,indent=2),encoding='utf-8')
        reference = {p.name:sha(p) for p in (target/'reference').iterdir() if p.is_file()}
        (target/'reference_manifest.json').write_text(json.dumps(reference,indent=2),encoding='utf-8')
        manifest = {p.relative_to(target).as_posix():sha(p) for p in target.rglob('*')
                    if p.is_file() and (p.suffix in ('.py','.txt') or p.name in
                       ('README.md','job.json','expected_data.json','references.json','reference_manifest.json'))}
        (target/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(target.name, len(manifest))


if __name__ == '__main__':
    prepare()
