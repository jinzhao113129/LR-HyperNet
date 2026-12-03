"""队列控制流CPU测试；不启动GPU或真实训练。"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import queue as std_queue
import importlib.util
spec = importlib.util.spec_from_file_location('serial_runner', Path(__file__).with_name('run_serial.py'))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = SimpleNamespace(data=self.root/'data', gpu=0, batch=8)

    def finish(self, out):
        out.mkdir(exist_ok=True)
        names = ('best_raw','best_ema','last_raw','last_ema')
        q.save(out/'evaluation.json', {n:{'count':934} for n in names})
        for n in names: (out/(n+'.npz')).write_bytes(b'test')

    def test_three_order(self):
        actions = []
        def fake(cmd,cwd,log):
            actions.append((cwd.name,cmd[2]))
            if cmd[2]=='smoke': Path(cmd[cmd.index('--output')+1]).write_text('{}')
            if cmd[2]=='train': self.finish(Path(cmd[cmd.index('--output')+1]))
        with patch.object(q,'call',side_effect=fake):
            for name in q.PACKAGES: q.run_item(self.root/name,self.root/(name+'_out'),self.args)
        self.assertEqual(actions,[(n,a) for n in q.PACKAGES for a in ('check','smoke','train')])

    def test_failure_stops(self):
        with patch.object(q,'call',side_effect=RuntimeError('failure')) as call:
            with self.assertRaises(RuntimeError): q.run_item(self.root/'pkg',self.root/'out',self.args)
            self.assertEqual(call.call_count,1)

    def test_complete_skip(self):
        out=self.root/'out'; self.finish(out)
        with patch.object(q,'call') as call: q.run_item(self.root/'pkg',out,self.args)
        self.assertEqual(call.call_count,1)
        (out/'last_ema.npz').unlink()
        self.assertFalse(q.complete(out))

    def test_resume_finished_only_evaluate(self):
        import torch
        out=self.root/'out';out.mkdir()
        torch.save({'epoch':52,'no_improve':15},out/'last.pth')
        out.with_suffix('.smoke.json').write_text('{}')
        actions=[]
        def fake(cmd,cwd,log):
            actions.append(cmd[2])
            if cmd[2]=='evaluate':self.finish(out)
        with patch.object(q,'call',side_effect=fake):q.run_item(self.root/'pkg',out,self.args)
        self.assertEqual(actions,['check','evaluate'])

    def test_resume_unfinished(self):
        import torch
        out=self.root/'out';out.mkdir()
        torch.save({'epoch':3,'no_improve':2},out/'last.pth')
        out.with_suffix('.smoke.json').write_text('{}')
        commands=[]
        def fake(cmd,cwd,log):
            commands.append(cmd)
            if cmd[2]=='train':self.finish(out)
        with patch.object(q,'call',side_effect=fake):q.run_item(self.root/'pkg',out,self.args)
        self.assertIn('--resume',commands[-1])

    def test_lock_refusal(self):
        out=self.root/'out';out.mkdir();(out/'last.pth').touch()
        (out/'.running.lock').touch();out.with_suffix('.smoke.json').write_text('{}')
        with patch.object(q,'call'):
            with self.assertRaisesRegex(RuntimeError,'训练锁'):q.run_item(self.root/'pkg',out,self.args)

if __name__=='__main__':unittest.main()
