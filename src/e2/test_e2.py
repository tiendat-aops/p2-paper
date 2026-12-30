import math
import torch
from losses_6way import compute_verifier_loss as loss
from torch.nn.functional import softplus

x=[torch.tensor(z,requires_grad=True) for z in ([-3.,-1.,88.],[2.,4.],[.5,1.])]
e=[2,2,0]
got=loss('balanced',x,e)
bce=loss('L1_bce',x,e)
expected=torch.stack([softplus(1+g-v).mean() for g in [x[0][:1],x[1][:1],x[2]] for v in (x[0][1],x[1][1])]).mean()+.1*bce
torch.testing.assert_close(got,expected)
assert abs(got.item()-1.3572038281)<1e-6
got.backward()
assert x[0].grad[-1]==0 and all(torch.isfinite(z.grad).all() for z in x)
torch.testing.assert_close(loss('balanced',x[:2],e[:2]),loss('L3_pooled_step_auc',x[:2],e[:2]))
for labels in [[0],[1]]:
    torch.testing.assert_close(loss('balanced',x[:1],labels),.1*loss('L1_bce',x[:1],labels))
z=[torch.tensor([2.]),torch.tensor([0.])]
torch.testing.assert_close(loss('balanced',z,[1,0]),loss('L6_cross_margin',z,[1,0]))
print("balanced loss PASS")
a=torch.randn((256,256),device="cuda",dtype=torch.bfloat16,requires_grad=True)
(a@a).float().mean().backward()
assert torch.isfinite(a.grad).all()
print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability(),"BF16 PASS")
