import unittest,torch
from components import lift,inner,origin_exp,centroid,translate,GyroFeatureNorm
class GeometryTests(unittest.TestCase):
 def test_constraint(self):
  h=origin_exp(torch.randn(5,8,dtype=torch.double)*.2);torch.testing.assert_close(inner(h,h),-torch.ones(5,1,dtype=torch.double))
 def test_inverse_boost(self):
  h=origin_exp(torch.randn(5,8,dtype=torch.double)*.2);a=centroid(h);inv=torch.cat((a[:,:1],-a[:,1:]),-1);torch.testing.assert_close(translate(inv,translate(a,h)),h)
 def test_eval_batch_independence(self):
  m=GyroFeatureNorm(8).eval();x=torch.randn(4,8,12);torch.testing.assert_close(m(x),torch.cat([m(v[None]) for v in x]))
