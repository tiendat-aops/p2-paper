"""One objective per trainer process. The bank stores detached past extrema."""
import math
from collections import deque
import torch
import torch.nn.functional as F
from losses_6way import compute_verifier_loss, _smooth_max

variants = ('L7_bank','L4_bce01','L6_bce02','L6_hard','L7_dual','L7_noC','L7_noU')
bank = [deque(maxlen=256),deque(maxlen=256)]
dual = [1.,1.]
budgets = (.10,.05)

def objective(loss_type, trace_logits, first_error_steps, margin, **kw):
    z, e = trace_logits, first_error_steps
    def base(kind):
        return compute_verifier_loss(kind,z,e,margin=margin,**kw)
    bce = base('L1_bce')
    within, v, c, u = [], [], [], []
    for x,i in zip(z,e):
        if i==0:
            c.append(_smooth_max(x))
        else:
            v.append(x[i-1])
            if i>1:
                u.append(_smooth_max(x[:i-1]))
                within.append(F.softplus(margin+u[-1]-v[-1]))
    w = torch.stack(within).mean() if within else bce*0
    if loss_type=='L4_bce01':
        return w+.1*bce if within else bce
    if loss_type=='L6_bce02':
        return base('L6_cross_margin')+.1*bce
    if loss_type=='L6_hard':
        if not v or not c+u:
            return .1*bce
        return .1*bce+F.softplus(margin+torch.stack(c+u).max()-torch.stack(v)).mean()
    loss = .1*bce + .5*w
    if loss_type=='L7_dual':
        # Smoothed constraints at zero, with first-step errors contributing zero early risk.
        if v:
            loss = loss+F.softplus(margin-torch.stack(v)).mean()
        for j,g in enumerate((c,u)):
            n = len(c) if j==0 else len(v)
            if n:
                risk = torch.sigmoid(torch.stack(g)/.5).sum()/n if g else bce*0
                gap = risk-budgets[j]
                loss = loss+dual[j]*gap
                dual[j] = min(20.,max(0.,dual[j]+.2*gap.detach().item()))
        return loss
    # Same warmup for all ablations. Include empty valid prefixes in U quantile.
    warm = min(map(len,bank))<20
    q = []
    for j,g in enumerate((c,u)):
        if not warm and loss_type!=('L7_noC','L7_noU')[j]:
            q.append(sorted(bank[j])[math.ceil((1-budgets[j])*len(bank[j]))-1])
        if g:
            bank[j].extend(torch.stack(g).detach().tolist())
        if j==1:
            bank[j].extend([-math.inf]*(len(v)-len(u)))
    if warm:
        return base('L6_cross_margin')
    if v and math.isfinite(max(q)):
        loss = loss+F.softplus(margin+max(q)-torch.stack(v)).mean()
    return loss

if __name__=='__main__':
    for kind in variants:
        for buf in bank:
            buf.clear()
        for _ in range(25):
            for labels in ([0,1,2],[0],[1],[2]):
                xs=[torch.randn(3,requires_grad=True) for _ in labels]
                l=objective(kind,xs,labels,1.)
                l.backward()
                assert torch.isfinite(l) and all(torch.isfinite(x.grad).all() for x in xs)
        print(kind,'PASS')
