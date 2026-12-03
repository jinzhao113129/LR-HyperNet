"""核对三份单路快测包，生成校验清单和ZIP，不接触远端作业。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT.parent
VARIANTS = ('diffpool', 'derf', 'asb')


def sha(path: Path) -> str:
    """计算普通交付文件SHA256。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_files(folder: Path) -> list[Path]:
    """只打包代码、说明和验证产物，不包含缓存、数据或权重。"""
    return sorted(p for p in folder.rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.h5', '.pth', '.pt'))


def zip_files(target: Path, entries: list[tuple[Path, str]]) -> dict:
    """压缩后重新逐文件比对内容及CRC，保存ZIP哈希。"""
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for source, name in entries:
            archive.write(source, name)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for source, name in entries:
            assert hashlib.sha256(archive.read(name)).hexdigest() == sha(source), name
    record = dict(file=target.name, bytes=target.stat().st_size, sha256=sha(target), entries=len(entries))
    target.with_suffix('.zip.sha256').write_text(record['sha256'] + '  ' + target.name + '\n', encoding='utf-8')
    return record


def main() -> None:
    """全部验收材料存在才交付；未做GPU明确保留NOT RUN。"""
    rows = []
    for variant in VARIANTS:
        p = OUTPUTS / f'secnet_{variant}_quick_20261129'
        cpu = json.loads((p / 'cpu_test_results.json').read_text())
        full = json.loads((p / 'runs/local_check_20261129/full_cpu.json').read_text())
        check = json.loads((p / 'runs/local_check_20261129/check.json').read_text())
        assert cpu['passed'] and cpu['tests_run'] == 38 and full['passed']
        assert check['job'] == variant and check['architecture']['snn'] is False
        for name, value in json.loads((p / 'source_manifest.json').read_text()).items():
            assert sha(p / name) == value, name
        row = dict(variant=variant, cpu_tests=cpu['tests_run'], parameters=full['parameters'],
                   baseline_parameters=full['baseline_parameters'],
                   parameter_change=full['parameters'] - full['baseline_parameters'],
                   data_source_check=True, full_10240_cpu_forward=True,
                   gpu_smoke='NOT RUN', training='NOT RUN')
        footer = ('\n## 本地验收结果\n\n38项CPU测试通过，0失败；其中18项为本轮组件测试，'
                  '20项为继承回归，三个包重复执行同一套测试，不能相加为114项独立测试。'
                  '真实轻量H5的SHA/形状/值域及源码校验通过；26份Python源码语法通过。'
                  '读取真实测试H5单条10240点数据，正式尺寸网络CPU eval前向输出有限。'
                  '完整尺寸反传、GPU显存/吞吐和准确率均未验证。\n\n'
                  f'完整模型{row["parameters"]:,}参数，基础网络{row["baseline_parameters"]:,}，'
                  f'变化{row["parameter_change"]:+,}。CPU检查日志见cpu_test.log，'
                  '真实数据检查见runs/local_check_20261129/。诊断日志包括差分lambda/负权重比例、'
                  'Derf缩放/平移/饱和比例或ASB阈值/掩码比例/额外谱权重；'
                  '训练与验证诊断分别标注为最后一个batch，不冒充整轮均值。\n')
        readme = (p / 'README.md').read_text(encoding='utf-8').split('\n## 本地验收结果')[0]
        (p / 'README.md').write_text(readme + footer, encoding='utf-8')
        (p / 'delivery_verification.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
        files = {f.relative_to(p).as_posix(): sha(f) for f in package_files(p)
                 if f.name != 'package_sha256.json'}
        (p / 'package_sha256.json').write_text(json.dumps(files, indent=2), encoding='utf-8')
        row['zip'] = zip_files(p.with_suffix('.zip'), [(f, p.name + '/' + f.relative_to(p).as_posix())
                                                       for f in package_files(p)])
        rows.append(row)
    for name in ('sdna_hgate_dual_quick_20261128', 'lorentz_replace_quick_20261128'):
        p = OUTPUTS / name
        for rel, value in json.loads((p / 'source_manifest.json').read_text()).items():
            assert sha(p / rel) == value, 'Existing package changed: ' + name + '/' + rel
    delivery = ROOT / '交付说明.txt'
    delivery.write_text('''三个单路SECNet独立快测（2026年11月29日）

1. secnet_diffpool_quick_20261129：只替换末阶段邻域汇总，DIFF启发的差分注意力。
2. secnet_derf_quick_20261129：只替换末阶段局部路径的三个BN，CVPR2026 Derf。
3. secnet_asb_quick_20261129：只改末阶段中心轴FFT滤波，ICML2024 ASB启发的能量掩码。

三个包互不依赖，均是单路SECNet，不含SNN，不加双曲门控/G16/CSA。沿用现有轻量数据，不下载新数据，不加载旧权重或外部预训练。分别从零测，不叠加。准确率优先，外部成绩不作为预计提升。

每包均有完整README、原文方法和适配差异、数据/源码SHA、CPU报告、真实数据CPU检查，以及GPU冒烟/测速/训练/恢复/评估入口。先按README验收，再用空闲且获准的卡启动，不能中断当前两个任务。GPU未验收，不直接承诺显存、时间或提点。

默认batch8/累积4、100轮/早停15、EMA.999、seed42。运行前测试batch4/8/16，固定配置。包不含H5/权重/环境，复用现有train3596/test934、10240点轻量H5及Torch/NumPy/h5py环境。各项输出新目录，不能共享checkpoint或smoke文件。

当前SDNA双分支和Lorentz实验保持不动；本次没有查询远端PID，也没有启动训练。此前sdna_three_components_20261129是已停止的草稿，不属于交付。
''', encoding='utf-8')
    handoff = ROOT / '给豆包.txt'
    handoff.write_text('''【背景】用户要求再准备三个新组件，并明确只做SECNet单路，不向SNN分支加。
【已完成】独立包位于D:\\UserData\\Desktop\\学习\\进组\\codex_outputs\\secnet_diffpool_quick_20261129、secnet_derf_quick_20261129、secnet_asb_quick_20261129。统一说明在同级secnet_three_components_20261129/研究说明.txt。
【请审查】DIFF局部均值Query/原特征V/RMS是适配，不是完整Transformer；Derf只替换最后local路径3个BN，不能把原LN消融当BN证据；ASB零初始化额外谱权重、阈值.5、STE代理梯度及中心索引轴的语义已明示。重点核对位置、源公式与适配边界。
【测试】每包38项CPU测试通过（同一套18新＋20继承，不是114独立测试），数据SHA和源码检查通过，正式10240点单条真实H5 CPU前向有限；小输入真实单路各5步反传及恢复通过。GPU/完整尺寸反传/准确率未验证。
【不要做】不要改正在跑的SDNA/Lorentz，不运行已停止SDNA草稿，不把三组件合并，不重跑旧基础组，不写已提点或GPU通过，不提交Git，不直接同步飞书；需要更新时由用户先审稿。
''', encoding='utf-8')
    entries = [(delivery, delivery.name), (handoff, handoff.name),
               (ROOT / '研究说明.txt', '研究说明.txt')]
    for variant in VARIANTS:
        p = OUTPUTS / f'secnet_{variant}_quick_20261129'
        entries.extend((f, p.name + '/' + f.relative_to(p).as_posix()) for f in package_files(p))
    bundle = zip_files(OUTPUTS / 'SECNet三个单路组件_快测交付_20261129.zip', entries)
    report = dict(packages=rows, bundle=bundle, prior_frozen_packages_unchanged=True,
                  remote_inspected=False, gpu_smoke='NOT RUN', training='NOT RUN')
    (ROOT / 'delivery_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
