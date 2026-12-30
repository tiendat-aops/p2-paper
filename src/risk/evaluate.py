"""Risk versus localization. Test oracle is diagnostic only. CPU, stdlib."""
import math, csv, json, collections, statistics, os
from pathlib import Path
from bisect import bisect_right as br
root=Path(__file__).resolve().parent
paths=sorted((root.parent/'outputs').glob('wave*/metrics.json'))+sorted((root/'outputs').glob('wave*/metrics.json'))
assert len(paths)>=31
def dump(name,rows):
    tmp=root/f'{name}.{os.getpid()}.tmp'
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(root/(name+'.csv'))

def extremum(r):
    z,e=r['step_scores'],r['first_error_step']
    return max(z[:e-1] if e else z,default=-math.inf)

def calibration(rows,group):
    d=[{},{}]
    for r in rows:
        key=r['problem_id' if group else 'solution_id']
        a=d[int(bool(r['first_error_step']))]
        a[key]=max(a.get(key,-math.inf),extremum(r))
    return [sorted(x.values()) for x in d]

def cutoff(x,p,dev):
    k=math.ceil((len(x)+int(dev))*(100-p)/100)
    return x[k-1] if k<=len(x) else math.inf

def selection(rows,t):
    # Simulated selection from the existing candidates. Abstain if none survive.
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r['problem_id']].append(r)
    sets=[g for g in groups.values() if len(g)>1]
    survivors=[[r for r in g if max(r['step_scores'])<=t] for g in sets]
    def success(key):
        return 100*statistics.mean(statistics.mean(key(r) for r in g) if g else 0 for g in survivors)
    return dict(multi=len(sets),coverage=100*statistics.mean(bool(g) for g in survivors),
                valid_yield=success(lambda r:not r['first_error_step']),
                answer_yield=success(lambda r:r['final_answer_correct'] is True))

results=[]
search=[]
for p in paths:
    m=json.loads(p.read_text())['datasets']
    for ds in ('processbench_full','prm800k','processbench'):
        def read(split):
            with (p.parent/f'preds_{ds}_{split}.jsonl').open() as f:
                return list(map(json.loads,f))
        dev,test=read('dev'),read('test')
        assert not set(r['problem_id'] for r in dev)&set(r['problem_id'] for r in test)
        c,u=calibration(test,False)
        pairs=[(extremum(r),r['step_scores'][r['first_error_step']-1]) for r in test if r['first_error_step']]
        assert len(pairs)==len(u) and len(c)+len(u)==len(test)
        lo,hi=[sorted(x[i] for x in pairs if x[0]<x[1]) for i in (0,1)]
        def exact(t):
            return 100*(br(lo,t)-br(hi,t))/len(u)
        def risk(x,t):
            return 100*(len(x)-br(x,t))/len(x)
        v=sorted(y for x,y in pairs)
        for a in (5,10,20,30):
            for b in (2,5,10):
                floor=max(cutoff(c,a,False),cutoff(u,b,False))
                proxy=risk(v,floor)
                oracle=max(exact(x) for x in [floor]+lo if x>=floor)
                assert proxy-b-1e-8<=exact(floor)<=oracle<=proxy+1e-8
                for grouped in (False,True):
                    dc,du=calibration(dev,grouped)
                    t=max(cutoff(dc,a,True),cutoff(du,b,True))
                    res=dict(run=p.parent.name,ds=ds,alpha=a,beta=b,grouped=grouped)
                    if ds=='processbench_full' and a==10 and b==5:
                        search.append(dict(**res,**selection(test,t)))
                    results.append(dict(**res,nC=len(dc),nU=len(du),threshold=t,
                        fpr=risk(c,t),early=risk(u,t),exact=exact(t),
                        dev_proxy=risk(sorted(r['step_scores'][r['first_error_step']-1] for r in dev if r['first_error_step']),t),
                        oracle=oracle,test_proxy=proxy,oracle_floor_exact=exact(floor),
                        auc=m[ds]['step_auroc'],solf1=m[ds]['sol_f1'],dispersion=m[ds]['t2_over_feas']))
dump('risk',results)
dump('selection',search)
print('runs',len(paths),'risk rows',len(results),'selection rows',len(search))
