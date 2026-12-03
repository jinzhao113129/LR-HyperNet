"""只读回收工具的CPU测试。"""
from pathlib import Path
import tempfile,json
import unittest
import torch,h5py,numpy as np
from collect_friend_audit import digest,h5_metadata,checkpoint_metadata,delivery_metadata

class Checks(unittest.TestCase):
    """不触碰真实训练及HPC文件。"""
    def test_h5_readonly(self):
        """元数据读取不改变H5。"""
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'test.h5'
            with h5py.File(p,'w') as f:
                f['data']=np.zeros((3,16,4),dtype='f4');f['label']=[1,1,1]
                f['mark']=[4,4,4];f['window']=[0,1,2];f['variant']=[0,0,0]
            before=digest(p);r=h5_metadata(p)
            self.assertEqual(r['records'],1);self.assertEqual(r['rows_per_record'],{3:1})
            self.assertEqual(before,digest(p));self.assertFalse(r['full_h5_sha_checked'])
    def test_actual_batch(self):
        """从保存world/batch/accum计算36，不照抄硬编码32。"""
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'test.pth'
            torch.save(dict(epoch=44,world_size=3,args=dict(batch_size=4,grad_accum=3),net={'classifier.1.weight':torch.zeros(2,3)}),p)
            before=digest(p);r=checkpoint_metadata(p)
            self.assertEqual(r['effective_batch_from_saved_recipe'],36)
            self.assertEqual(before,digest(p))
    def test_source_mismatch_reported(self):
        """源码变化留在报告，不修改文件来对齐。"""
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/'common.py';p.write_text('initial')
            (root/'source_manifest.json').write_text(json.dumps({'common.py':{'sha256':digest(p)}}))
            self.assertEqual(delivery_metadata(root)['manifest_mismatches'],[])
            p.write_text('changed')
            self.assertEqual(delivery_metadata(root)['manifest_mismatches'],['common.py'])
            self.assertEqual(p.read_text(),'changed')

if __name__=='__main__':unittest.main(verbosity=2)
