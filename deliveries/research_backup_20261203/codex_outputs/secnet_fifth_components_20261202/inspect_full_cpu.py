"""逐包核验数据与冻结源码，使用真实10240点做CPU前向；不占GPU。"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    """输入包与轻量H5目录，输出CPU尺寸验收与源码身份。"""
    parser=argparse.ArgumentParser()
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    args=parser.parse_args()
    root=args.package.resolve()
    sys.path.insert(0,str(root))
    import torch
    import h5py
    import run
    torch.set_num_threads(2)
    source=run.source_identity()
    data=run.inspect_data(args.data)
    job=json.loads((root/'job.json').read_text(encoding='utf-8'))['job']
    with h5py.File(args.data/'test.h5') as f:
        points=torch.tensor(f['data'][:1],dtype=torch.float32).transpose(1,2)
    torch.manual_seed(42)
    model=run.make_model(job).eval()
    start=time.perf_counter()
    with torch.no_grad():logits=model(points)
    assert logits.shape==(1,101) and torch.isfinite(logits).all()
    report=dict(passed=True,job=job,source_manifest_sha256=source,data=data,
        shape=list(logits.shape),finite=True,seconds=time.perf_counter()-start,
        parameters=sum(p.numel() for p in model.parameters()),
        diagnostics=run.component_diagnostics(model),gpu_tested=False,training_started=False)
    (root/'full_cpu_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
