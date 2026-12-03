import json,torch
from run import make_model
torch.set_num_threads(2);report={}
for job in ('lres','gyronorm','channelrealloc'):
 torch.manual_seed(42);m=make_model(job,tiny=True).train();o=torch.optim.AdamW(m.parameters());x=torch.rand(2,4,128)
 for step in range(5):
  o.zero_grad();y=m(x);torch.nn.functional.cross_entropy(y,torch.tensor([1,2])).backward();o.step();assert torch.isfinite(y).all();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
 markers={'lres':'log_weight','gyronorm':'bn_local_list.2.bias','channelrealloc':'decompose.weight'};g={n:float(p.grad.norm()) for n,p in m.named_parameters() if markers[job] in n};assert g and all(v>0 for v in g.values()),g
 r=make_model(job,tiny=True);r.load_state_dict(m.state_dict(),strict=True);m.eval();r.eval();torch.manual_seed(99);a=m(x);torch.manual_seed(99);b=r(x);assert torch.equal(a,b)
 report[job]={'finite_five_steps':True,'new_gradients':g,'strict_reload_bitwise':True}
print(json.dumps(report,indent=2));open('integration_results.json','w').write(json.dumps(report,indent=2))
