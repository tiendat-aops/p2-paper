"""Paired problem bootstrap with dev refit and fixed training seeds, full PB."""
import csv, json, math
from pathlib import Path
import numpy as np
from evaluate import paths, root, calibration, extremum, dump, results

def ranks(x):
    x=np.array(x)
    return (x[:,None]>x).sum(1)+.5*(x[:,None]==x).sum(1)
cor=[]
for ds in ['processbench_full','prm800k','processbench']:
    records=[r for r in results if r['ds']==ds and r['alpha']==10 and r['beta']==5 and r['grouped']]
    for key in ['dev_proxy','auc','solf1','dispersion']:
        for target in ['oracle','exact']:
            cor.append(dict(ds=ds,n=len(records),predictor=key,target=target,
                spearman=np.corrcoef(ranks([r[key] for r in records]),ranks([r[target] for r in records]))[0,1]))
dump('correlation',cor)

def load(p,split):
    with (p.parent/f'preds_processbench_full_{split}.jsonl').open() as f:
        return sorted(map(json.loads,f),key=lambda x:x['solution_id'])

runs=[p for p in paths if p.parent.name.startswith(('waveA_', 'waveR_'))]
dev,test=[load(runs[0],s) for s in ('dev','test')]
rng=np.random.default_rng(20261218)
def ids(rows):
    return np.unique([r['problem_id'] for r in rows],return_inverse=True)
def boot(keys):
    return rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=1000)
dk,di=ids(dev)
tk,ti=ids(test)
dw=boot(dk)
tw=boot(tk)
def signature(rows):
    return [(r['problem_id'],r['solution_id'],r['first_error_step']) for r in rows]
def fit(rows,err,budget):
    # Resample whole dev problems, with multiplicities, then condition on group membership.
    m={}
    for r,k in zip(rows,di):
        if bool(r['first_error_step'])==err:m[k]=max(m.get(k,-np.inf),extremum(r))
    order=sorted(m,key=m.get)
    cw=dw[:,order].cumsum(1)
    need=np.ceil((cw[:,-1]+1)*(100-budget)/100)
    return np.array([m[k] for k in order]+[np.inf])[(cw<need[:,None]).sum(1)]
def replay(rows,t,err):
    ix=np.array([j for j,r in enumerate(rows) if bool(r['first_error_step'])==err])
    z=np.array([extremum(rows[j]) for j in ix])
    weight=tw[:,ti[ix]]
    def pct(mask):
        return 100*(weight*mask).sum(1)/weight.sum(1)
    out=[pct(z>t)]
    if err:
        v=np.array([rows[j]['step_scores'][rows[j]['first_error_step']-1] for j in ix])
        out.append(pct((z<=t)&(t<v)))
    return out
values={}
for p in runs:
    m=json.loads(p.read_text())
    d,x=[load(p,s) for s in ('dev','test')]
    assert signature(d)==signature(dev) and signature(x)==signature(test)
    t=np.maximum(fit(d,False,10),fit(d,True,5))[:,None]
    values.setdefault(m['loss_type'],{})[m['seed']]=np.array(replay(x,t,False)+replay(x,t,True))
rows=[]
for method,a in values.items():
    for baseline in ['L1_bce','L3_pooled_step_auc','L6_cross_margin']:
        if method==baseline:continue
        b=values[baseline]
        seeds=sorted(a.keys()&b.keys())
        dif=np.mean([a[s]-b[s] for s in seeds],axis=0)
        for k,v in zip(['fpr','early','exact'],dif):
            low,med,high=np.percentile(v,[2.5,50,97.5])
            rows.append(dict(method=method,baseline=baseline,seeds=str(seeds),metric=k,low=low,median=med,high=high))
dump('bootstrap',rows)
