"""单卡导出全部窗口预测，按mark平均三窗logits，标签仅评价。"""
import argparse,json
from pathlib import Path
import h5py,numpy as np,torch
from common import build_model,seed_all,dump_json
from data_io import EventH5,inspect_data
from train_ddp import load_checkpoint

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch',type=int,default=4);a=p.parse_args()
    report=inspect_data(a.data);state=load_checkpoint(a.checkpoint)
    if state['data_fingerprint']!=report['manifest_sha256'] or not state['args'].get('imp_dual'):raise ValueError('数据或模型不匹配')
    a.out.mkdir(parents=True,exist_ok=False);seed_all(42);m=build_model().cuda().eval();m.load_state_dict(state['net'],strict=True)
    data=EventH5(a.data/'test.h5');loader=torch.utils.data.DataLoader(data,batch_size=a.batch,shuffle=False,num_workers=0);values=[];labels=[];positions=[]
    with torch.inference_mode():
        for x,y,idx in loader:
            values.append(m(x.cuda()).cpu().numpy());labels.extend(y.numpy());positions.extend(idx.numpy())
    logits=np.concatenate(values);labels=np.asarray(labels);positions=np.asarray(positions)
    with h5py.File(a.data/'test.h5') as f:marks=f['mark'][:].reshape(-1)
    if not np.array_equal(positions,np.arange(len(data))):raise ValueError('测试覆盖异常')
    ids=np.unique(marks);scores=[];target=[]
    for mark in ids:
        rows=np.flatnonzero(marks==mark)
        if len(rows)!=3 or len(np.unique(labels[rows]))!=1:raise ValueError('测试mark不是三窗同标签')
        scores.append(logits[rows].mean(0));target.append(labels[rows[0]])
    scores=np.asarray(scores);target=np.asarray(target)
    np.savez_compressed(a.out/'predictions.npz',window_logits=logits,window_labels=labels,window_marks=marks,record_logits=scores,record_labels=target,record_marks=ids)
    dump_json(a.out/'metrics.json',dict(window_accuracy=float((logits.argmax(1)==labels).mean()*100),records_accuracy=float((scores.argmax(1)==target).mean()*100),window_count=len(data),record_count=len(ids),weights='raw',seed=42,aggregation='mean three window logits; not learned Stage2'))
if __name__=='__main__':main()
