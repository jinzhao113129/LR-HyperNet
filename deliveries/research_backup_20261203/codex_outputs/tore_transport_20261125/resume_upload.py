"""通过SSH标准输入断点上传；密码只由交互输入，不落盘。"""
import argparse
import getpass
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time
sys.path.insert(0, r'D:/数据集/NCaltech/transfer_runtime')
import paramiko

ROOT=Path(r'D:/数据集/NCaltech/tore_matched_k3_verified_cache_20261125')
REMOTE='/home/zhaojin/data/tore_matched_k3_verified_cache_20261125/'

def command(client, code):
    """远端只运行固定Python片段并检查退出码。"""
    code="import hashlib\ndef hd(f):\n h=hashlib.sha256()\n for b in iter(lambda:f.read(8388608),b''): h.update(b)\n return h\n"+code
    _,out,err=client.exec_command('/home/zhaojin/venv/bin/python -c '+shlex.quote(code))
    value=out.read().decode(); error=err.read().decode()
    if out.channel.recv_exit_status(): raise RuntimeError(error)
    return value.strip()

def prefix(path,count):
    """计算本地指定长度前缀SHA。"""
    h=hashlib.sha256()
    with path.open('rb') as f:
        while count:
            b=f.read(min(count,8<<20))
            if not b: raise ValueError('前缀长度越界')
            h.update(b);count-=len(b)
    return h.hexdigest()

def send(client,path):
    """前缀完全一致才追加；完成后全文件SHA验收。"""
    remote=REMOTE+path.name
    code="import pathlib,hashlib,json;p=pathlib.Path(%r);print(json.dumps({'size':p.stat().st_size if p.exists() else 0,'sha':hd(p.open('rb')).hexdigest() if p.exists() else hashlib.sha256().hexdigest()}))"%remote
    state=json.loads(command(client,code)); offset=state['size']; size=path.stat().st_size
    if offset>size or prefix(path,offset)!=state['sha']: raise ValueError('远端前缀不一致，保留文件并停止')
    print(json.dumps(dict(file=path.name,resume_bytes=offset,total=size)),flush=True)
    if offset<size:
        code="import sys,pathlib,os;p=pathlib.Path(%r);assert (p.stat().st_size if p.exists() else 0)==%d;f=p.open('ab');left=%d\nwhile left:\n b=sys.stdin.buffer.read(min(left,1048576));assert b,'连接中断';f.write(b);left-=len(b)\nf.flush();os.fsync(f.fileno());f.close()"%(remote,offset,size-offset)
        channel=client.get_transport().open_session();channel.exec_command('/home/zhaojin/venv/bin/python -c '+shlex.quote(code))
        with path.open('rb') as f:
            f.seek(offset)
            while b:=f.read(1<<20): channel.sendall(b)
        channel.shutdown_write()
        if channel.recv_exit_status(): raise RuntimeError(channel.recv_stderr(65536).decode())
    expected=prefix(path,size)
    actual=command(client,"import hashlib;print(hd(open(%r,'rb')).hexdigest())"%remote)
    if actual!=expected: raise ValueError('全文件SHA不符')
    print(json.dumps(dict(file=path.name,verified=True,sha256=actual)),flush=True)

parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=61030);args=parser.parse_args()
client=paramiko.SSHClient();client.load_system_host_keys()
client.connect('160.30.231.177',port=args.port,username='zhaojin',password=getpass.getpass('SSH password: '),look_for_keys=False,allow_agent=False,timeout=20)
client.get_transport().set_keepalive(30)
try:
    for name in ['train.h5','test.h5','cache_manifest.json']: send(client,ROOT/name)
    print('UPLOAD_COMPLETE_ALL_SHA_VERIFIED',flush=True)
finally: client.close()
