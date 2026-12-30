"""Fail on stale artifacts, unbound results, broken identities and changed comparisons."""

import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

if not __debug__:
    sys.exit("Run without -O")
root = Path(__file__).resolve().parent
assert Path.cwd() == root
for line in Path("snapshot.sha256").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
with TemporaryDirectory() as d:
    tmp = Path(d)
    for dr in ["data", "src"]:
        (tmp / dr).symlink_to(root / dr)
    for dr in ["tables", "figures"]:
        (tmp / dr).mkdir()
    subprocess.run([sys.executable, str(root / "generate.py")], cwd=d, check=True)
    for pattern in ["tables/**/*.tex", "figures/**/*.pdf"]:
        files = {p.relative_to(tmp) for p in tmp.glob(pattern)}
        assert files == set(Path().glob(pattern)), pattern
        for f in files:
            assert f.read_bytes() == (tmp / f).read_bytes(), f
values = dict(
    re.findall(
        r"\\newcommand\{\\res(\w+)\}\{([^}]+)\}", Path("tables/values.tex").read_text()
    )
)
active = dict(re.findall(r"\\newcommand\{\\res(\w+)\}\{([^}]+)\}", Path("tables/v13/values.tex").read_text()))
paper = "\n".join(Path(f + ".tex").read_text() for f in ("main", "appendix", "opening", "theory", "results", "protocol", "support"))
for name in re.findall(r"\\res([A-Z]\w*)", paper):
    assert name in active, name
for line in paper.splitlines():
    clean = re.sub(
        r"jia-etal-2026-weakest|/100|10\^\{-4\}|Qwen2\.5-1\.5B|Qwen[23]\.5|PRM800K|A100|RTX 5090|11pt|Table~14|95\\%|100\\%|100\\,|0\.94\\textwidth|[0-9]pt",
        "",
        line,
    )
    assert not re.search(r"\d+\.\d+|(?<![\w])\d{2,}|\d+\\%", clean), line
assert {
    k.strip()
    for raw in re.findall(r"\\cite[pt](?:\[[^]]+\])?\{([^}]+)\}", paper)
    for k in raw.split(",")
} <= set(
    re.findall(r"@\w+\{([^,]+)", Path("references.bib").read_text())
)
# Independent means and direction checks on the archived metrics.
records = [
    json.loads(p.read_text()) for p in Path("data").glob("wave[ABC]_*/metrics.json")
]
assert len(records) == int(values["Count"])
pb = "processbench_full"


def get(loss, field, ds=pb, model="Qwen/Qwen3.5-4B", seed=None, n=2000):
    a = [
        r["datasets"][ds][field]
        for r in records
        if r["model"] == model
        and r["train_size"] == n
        and r["loss_type"].startswith(f"L{loss}_")
        and (seed is None or seed == r["seed"])
    ]
    assert len(a) == (
        3
        if model.endswith("3.5-4B")
        and n == 2000
        and loss in [1, 3, 4, 6]
        and seed is None
        else 1
    )
    return mean(a)


for i, w in enumerate("One Two Three Four Five Six".split(), 1):
    for suf, key in zip(
        "F Ex Cl I D R T A H K".split(),
        "sol_f1 exact_err_acc clean_acc t1_misordering t2_dispersion t2_over_feas t3_total step_auroc t3_clean_tradeoff t3_calibration_shift".split(),
    ):
        assert f"{get(i, key):.1f}" == values[w + suf]
    assert values[w + "Gap"] == f"{get(6, 'sol_f1') - get(i, 'sol_f1'):.1f}"
for ds in [pb, "prm800k"]:
    assert get(3, "step_auroc", ds) > get(6, "step_auroc", ds)
    assert get(3, "sol_f1", ds) < get(6, "sol_f1", ds)
for model in {r["model"] for r in records}:

    def at(l, k):
        return get(l, k, model=model, seed=42)

    assert at(4, "t1_misordering") < at(1, "t1_misordering")
    assert at(6, "sol_f1") > at(1, "sol_f1")
    assert (at(4, "sol_f1") > at(1, "sol_f1")) == model.endswith("3.5-4B")
    if not model.endswith("3.5-4B"):
        assert at(6, "t2_over_feas") > at(1, "t2_over_feas")
assert float(values["Reduction"]) < float(values["Target"])
extensions = [json.loads(p.read_text()) for pat in ("waveD_*", "waveC2_*")
              for p in Path("data").glob(pat + "/metrics.json")]
assert len(extensions) == 6 and len(records + extensions) == int(values["Total"])
assert values["MinOld"] == values["MinNew"]
assert "\\pending" not in paper
for student in extensions:
    if "with_teacher" in student["train_jsonl"]:
        baseline, = [x for x in records + extensions
                     if all(x[k] == student[k] for k in ("model", "seed", "train_size", "loss_type"))
                     and "with_teacher" not in x["train_jsonl"]]
        assert student["datasets"][pb]["sol_f1"] < baseline["datasets"][pb]["sol_f1"]

# Independent checks of the fixed-score bound and operating point.
with open("data/risk/risk.csv") as f:
    grid = list(csv.DictReader(f))
assert len(grid) == int(values["Total"]) * 3 * 4 * 3 * 2
for x in grid:
    d, s, best = map(float, (x["test_proxy"], x["oracle_floor_exact"], x["oracle"]))
    assert d - int(x["beta"]) - 1e-8 <= s <= best <= d + 1e-8
    if float(x["fpr"]) <= int(x["alpha"]) and float(x["early"]) <= int(x["beta"]):
        assert float(x["exact"]) <= best + 1e-8
primary = [x for x in grid if x["alpha"]==values["Alpha"] and x["beta"]==values["Beta"]
           and x["ds"]==pb and x["grouped"]=="True" and x["run"].startswith("waveA_")]
def risk_exact(loss):
    matched = [float(x["exact"]) for x in primary if f"_L{loss}_" in x["run"]]
    assert len(matched)==3
    return mean(matched)
assert f"{risk_exact(6):.1f}" == values["RiskSix"]
assert f"{risk_exact(6)-risk_exact(1):.1f}" == values["RiskGain"]
print(
    "PASS: snapshot, identities, paper macros, citations, comparisons, tables and vector figures"
)

# Cross-check oracle diagnostics, paired signs, and score units independently.
def read_focus(name):
    with open('data/focus/'+name+'.csv') as f:
        return list(csv.DictReader(f))
def keyed(rows):
    return {(r['ds'],r['loss'],r['seed']):r for r in rows}
scores=keyed(read_focus('scores'))
br=keyed(read_focus('bridge'))
assert len(br)==len(scores)==36 and scores.keys()==br.keys()
for key,row in scores.items():
    b=br[key]
    for m in ('oracle','best_g'):
        assert abs(float(row[m])-100*float(b[m]))<1e-7
    assert float(b['lower'])<=float(b['oracle'])+1e-9
    assert float(b['d'])**2<=2*float(b['eta'])+1e-9
    assert abs(float(row['upper'])-float(row['joint_cost'])-float(row['fit_cost'])-float(row['solf1']))<1e-7
for r in read_focus('contrasts'):
    a,b=r['contrast'][1:].split('-L')
    def value_for(l):
        return mean(float(v[r['metric']]) for (ds,k,_),v in scores.items() if ds==r['ds'] and k==l)
    assert abs(value_for(a)-value_for(b)-float(r['point']))<1e-7
    assert float(r['low'])<=float(r['high'])
assert int(values['ReplayDraws'].replace(',',''))==json.loads(Path('data/focus/design.json').read_text())['paired_draws']
print('PASS: paired contrasts, coverage, harmonic bounds, oracle diagnostics and units')

# E2 extended replay uses separate runs from Wave A.
def rq(name):
    with open('data/rq/'+name+'.csv') as f:
        return list(csv.DictReader(f))
inventory=rq('inventory')
assert len(inventory)==len(set(r['run'] for r in inventory))==int(values['MatchedRuns'])==72
assert len(rq('historical'))==2*int(values['AllRuns'])
sc={(r['model'],r['ds'],r['loss'],r['seed']):r for r in rq('scores')}
assert len(sc)==len(rq('scores'))==216
assert all(r['mr'] for r in inventory)
sets={'original':['42','1337','2026'],'extra':['17','101','314','777','2718']}
sets['all']=sets['original']+sets['extra']
for model in ['Qwen','Gemma','Math']:
    for ds in [pb,'prm800k','MR']:
        for seed in sets['all']:
            for loss in ['Bal','L3','L6']:
                s=sc[model,ds,loss,seed]
                if ds=='MR':
                    assert s['n']==values['MRSize'] and s['problems']==values['MRProblems']
                    assert s['cut']==sc[model,pb,loss,seed]['cut']
                for rule in ['zero','dev']:
                    x,y,f=[float(s[rule+'_'+k]) for k in ['exact','clean','f1']]
                    assert 0<=x<=100 and 0<=y<=100 and abs(2*x*y/(x+y)-f)<1e-7
short={(r['model'],r['loss'],r['seed']):r for r in rq('sensitivity')}
assert len(short)==len(rq('sensitivity'))==72
for (m,l,s),r in short.items():
    assert r['excluded']==values['Excluded']
    assert int(r['n'])+int(r['excluded'])==int(sc[m,pb,l,s]['n'])
assert len(rq('contrasts'))==324
for r in rq('contrasts'):
    m,d,ref,group,key=r['model'],r['ds'],r['ref'],r['group'],r['rule']+'_'+r['metric']
    diff=[float(sc[m,d,'L6',s][key])-float(sc[m,d,ref,s][key]) for s in sets[group]]
    assert abs(mean(diff)-float(r['point']))<1e-7
    assert float(r['high'])>=float(r['low']) and sum(v>0 for v in diff)==int(r['wins'])
    if d==pb and group=='all' and r['metric']=='f1':
        k=r['rule']
        reduced=mean(float(short[m,'L6',s][k])-float(short[m,ref,s][k]) for s in sets[group])
        assert reduced*mean(diff)>0
    if key=='zero_f1' and group=='all':
        if d==pb: assert mean(diff)>0
        elif ref=='L3': assert mean(diff)<0
print('PASS: RQ2 coverage, signs, paired differences, thresholds and both decision rules')

def ext(stem):
    with open('data/e3/'+stem+'.csv') as f:
        return list(csv.DictReader(f))
post=ext('summary')
assert len(post)==338 and len(set((r['run'],r['ds']) for r in post))==338
for a in post:
    lo,left,h,right=[float(a[k]) for k in ('lower','oracle_min','oracle','oracle_max')]
    assert -1e-8<=lo<=left+1e-8 and left<=h+1e-8 and h<=right+1e-8 and right<=1+1e-8
    assert abs(float(a['dev_exact'])+float(a['early_on_high'])-float(a['dev_V']))<1e-8
    assert max(float(a[k]) for k in ('zero','dev'))<=h+1e-8
    if a['ds']=='H2V':
        assert lo==0 and int(a['clean_n'])==int(values['ExternalClean'])
        assert int(a['clean_n'])+int(a['n'])==int(values['ExternalN'])
    elif a['run'].startswith('e2_'):
        y=sc[a['model'],a['ds'],a['loss'],a['seed']]
        for k in ('zero','dev'):
            assert abs(100*float(a[k])-float(y[k+'_f1']))<1e-7
    else:
        y,=[v for v in rq('historical') if v['run']==a['run'] and v['ds']==a['ds']]
        for k in ('zero','dev'):
            assert abs(100*float(a[k])-float(y[k+'_f1']))<1e-7
assert int(values['ExternalRaw'])==sum(int(values['External'+k]) for k in ['Length','Overlap','N'])
for model in ['Qwen','Gemma']:
    scores={(r['seed'],r['loss']):r for r in ext(model+'_scores')}
    assert len(scores)==9
    for (seed,loss),r in scores.items():
        b,=[a for a in post if (a['model'],a['ds'],a['seed'],a['loss'])==(model,'H2V',seed,loss)]
        assert float(r['PB_cut'])==float(sc[model,pb,loss,seed]['cut'])
        for k in ['zero','dev']:
            assert abs(float(r[k+'_solf1'])-100*float(b[k]))<1e-7
        z,=[v for v in ext('pairs') if v['m']==model and v['seed']==seed and (v['loss'][:2] if v['loss']!='balanced' else 'Bal')==loss]
        assert abs((float(z['up'])+float(z['down']))/2-float(r['pair']))<1e-7
        assert abs(float(z['joint'])-float(r['joint_zero']))<1e-7
    for r in ext(model+'_contrasts'):
        field={'zero':'zero_solf1','dev':'dev_solf1','pair':'pair'}[r['rule']]
        assert (r['primary']=='True')==(model=='Qwen' and field=='dev_solf1' and r['reference']=='Bal')
        delta=mean(float(scores[s,'L6'][field])-float(scores[s,r['reference']][field]) for s in sets['original'])
        assert abs(delta-float(r['point']))<1e-8 and float(r['low'])<=float(r['high'])
        if r['primary']=='True':assert float(r['low'])<0<float(r['high'])
print('PASS: E3 primary, controls, pair ties, calibrated decisions and fixed-score envelopes')

review=ext('review_runs')
assert len(review)==234
for r in review:
    def val(k):return float(r[k])
    assert abs(val('dev_exact')-val('dev_sep')-val('dev_inv'))<1e-7
    assert abs(val('deployed')-sum(val(k) for k in ('marginal','pairing','placement')))<1e-7
    old,=[a for a in post if a['run']==r['run'] and a['ds']==r['ds']]
    assert abs(val('deployed')-100*float(old['dev']))<1e-7
    assert abs(val('marginal')-100*float(old['oracle_min']))<1e-7
for d in ext('review_delta'):
    def delta(l,k):
        return mean(float(a[k]) for a in review if (a['model'],a['ds'],a['loss'])==(d['model'],d['ds'],l) and a['seed'] in sets[d['group']])
    for k in ('marginal','pairing','placement','deployed','dev_clean','dev_exact'):
        assert abs(delta('L6',k)-delta(d['reference'],k)-float(d[k]))<1e-7
for r in ext('pair_sides'):
    assert sum(int(r[k]) for k in ('joint','positive','negative','ties'))<=1600
    assert sum(int(r[k]) for k in ('same_batch','same_width','other_width'))==1600
    assert int(r['same_batch_diff'])==0
assert len(ext('prefix_flips'))==int(values['FlipCount'])
print('PASS: score decomposition, first-crossing identity and prefix audit')

v2=ext('v2_scores')
assert len(v2)==234
def slot(r):
    return r['model'],r['ds'],r['seed'],r['loss']
match={slot(a):a for a in post if a['run'].startswith('e2_')}
assert set(match)=={slot(r) for r in v2} and len(match)==234
for r in v2:
    a=match[slot(r)]
    assert a['run']==r['run']
    for field,target in [('oracle','oracle'),('deployed','dev'),('exact','dev_exact'),('residual','pair_cov_dev')]:
        assert abs(float(r[field])-float(a[target]))<1e-9
    for x,y,z in [('positive','valid','total'),('independent','residual','exact')]:
        assert abs(float(r[x])+float(r[y])-float(r[z]))<1e-9
swaps=ext('v2_swaps')
assert len({slot({**r,'loss':r['reference']}) for r in swaps})==len(swaps)==156
for r in swaps:
    x=match[slot({**r,'loss':r['reference']})]
    y=match[slot({**r,'loss':'L6'})]
    h00,h11,h10,h01=(float(r[k]) for k in ('h00','h11','h10','h01'))
    assert abs(h00-float(x['oracle']))+abs(h11-float(y['oracle']))<1e-9
    assert abs(float(r['marginal'])-(h10-h00+h11-h01)/2)<1e-9
    assert abs(float(r['rank'])-(h01-h00+h11-h10)/2)<1e-9
    assert abs(float(r['deployed'])-float(y['dev'])+float(x['dev']))<1e-9
    assert abs(sum(float(r[k]) for k in ('marginal','rank','placement'))-float(r['deployed']))<1e-9
    assert float(r['tie_change'])<1e-9
print('PASS: held-out scores, rank swaps, reversed tie order and original deployment rules')

rates=ext('v3_crossing')
assert len(rates)==234 and {slot(a) for a in rates}==set(match)
for r in rates:
    a=match[slot(r)]
    assert a['run']==r['run']
    for name in ('zero','dev'):
        v,u,both,e,c=(float(r[name+'_'+k]) for k in ('v','u','both','exact','clean'))
        assert 0<=both<=min(v,u) and abs(v-both-e)<1e-9
        assert abs((2*e*c/(e+c) if e+c else 0)-float(a[name]))<1e-9
    assert abs(float(r['sig_above'])+float(r['sig_below'])-float(r['mean_sig']))<1e-9
print('PASS: V3 crossings and deployed SolF1 on all frozen evaluations')

# Active manuscript. Test the numeric claims against the archived summaries
# separately from the byte-for-byte regeneration above.
import math
from statistics import NormalDist
from paper_v13 import rows, read, one, cells, sens
records = rows('runs')
keys={(r['data'],r['model'],r['arm'],int(r['seed'])) for r in records}
assert len(keys)==len(records)==180
assert keys=={(d,m,a,s) for d,m in cells for a in ('A','A_mean','BCE') for s in read('design')['seeds']}
def close(x,y):
    assert abs(float(x)-float(y)) < 1e-7, (x,y)
p_rows=rows('position')
for d,m in cells:
    def run_mean(arm,key):
        return mean(float(r[key]) for r in records if (r['data'],r['model'],r['arm'])==(d,m,arm))
    for control in ('A_mean','BCE'):
        a=one(rows('overall'),model=m,data=d,control=control)
        for key in ('hit','blocked','exact'):
            close(run_mean('A',key)-run_mean(control,key),a[key])
        areas=one(rows('bands'),data=d,family=m,control=control)
        close(areas['q0_100'],sum(float(areas[k])*w for k,w in zip(
            ('q0_50','q50_80','q80_90','q90_100'),(.5,.3,.1,.1))))
        assert float(areas['q0_100'])<0<float(areas['q80_90'])
    results=rows('refit')
    def value(policy,subset):
        return float(one(results,data=d,model=m,control='A_mean',rule=policy,subset=subset)['delta'])
    for subset in ['first','middle','late','all','K']:
        close(value('midpoint',subset)-value('global',subset),value('change',subset))
    for rule in ('global','midpoint'):
        x=one(rows('matched'),data=d,model=m,control='A_mean',rule=rule,subset='all')
        close(sum(float(x['alarm'+str(j)]) for j in range(3)), -value(rule,'K'))
        close(float(x['exact_A'])-float(x['exact_control']),value(rule,'all'))
        if rule=='global':
            assert float(x['alarm0'])>0>float(x['alarm2'])
        mix=one(rows('mixture'),data=d,model=m,rule=rule)
        w=float(mix['first_weight'])
        close(w*value(rule,'first')+(1-w)*float(mix['after_first_delta']),value(rule,'all'))
    # Independent vertex check of the TV distance. On a probability
    # triangle the intersection with a tie line is a segment. The L1
    # minimum occurs at an endpoint or where one coordinate equals w_i.
    groups=[one(p_rows,data=d,model=m,control='A_mean',band=band) for band in ('1','2-5','6+')]
    w,g=([float(r[k]) for r in groups] for k in ('share','exact'))
    candidates=[]
    for i in range(3):
        j,k=(i+1)%3,(i+2)%3
        for z in (0,w[i]):
            if g[j]==g[k]: continue
            a=(-z*g[i]-(1-z)*g[k])/(g[j]-g[k])
            b=1-z-a
            if min(z,a,b)>=-1e-10:
                candidates.append((abs(z-w[i])+abs(a-w[j])+abs(b-w[k]))/2)
    if candidates:close(sens(w,g),min(candidates))
    else:assert sens(w,g) is None and min(g)>0
    if d=='pb':
        eff=rows('effects4')+rows('effects9')
        for metric in ('zero_balanced_H','dev_raw_H'):
            r=one(eff,data=d,family=m,contrast='A-A_mean',metric=metric)
            if metric=='zero_balanced_H':assert float(r['delta'])>=2 and float(r['lo'])>0
            else:assert float(r['lo'])<=-1
for m in read('design')['models']:
    def paired_h(arm,seed):
        r=one(rows('e5_scores'),model=m,seed=str(seed),arm=arm,rule='zero')
        e,k=float(r['Exact']),float(r['CleanAcc'])
        close(r['H'],2*e*k/(e+k))
        return float(r['H'])
    for seed,delta in zip(read('design')['seeds'],read('e5')[m]['A-BCE']['per_seed'],strict=True):
        close(paired_h('A',seed)-paired_h('BCE',seed),delta)
normal=NormalDist()
toy=read('review_checks')['two_step']['results']
for name in ('A','mean'):
    r=toy[name]
    u,v=r['theta']
    if name=='mean':
        close(u,-1+math.log(.3/1.2))
        close(v,-1+math.log(.7/.5))
    cut=u+normal.inv_cdf(1-r['Q85']['b1']/100)
    close(normal.cdf(cut-u)*normal.cdf(cut-v),.85)
    close(normal.cdf(2+u-cut)*100,r['Q85']['E1'])
    close(normal.cdf(cut-u)*normal.cdf(2+v-cut)*100,r['Q85']['E2'])
delta=toy['A']['delta_pp']
close(-delta['E2']/(delta['E1']-delta['E2']),delta['break_even_error1_prior'])
assert len(set(re.findall(r'\\includegraphics\[[^]]*\]\{(figures/v13/[^}]+)\}',paper)))==4
assert paper.count(r'\caption{')==19 and paper.count('RQ1.')==paper.count('RQ2.')==1
assert r'\usepackage[review]{acl}' in paper
assert not set(re.findall(r'\\ref\{([^}]+)\}',paper))-set(re.findall(r'\\label\{([^}]+)\}',paper))
print('PASS: current ACL draft, E5 paired differences, 90 checkpoints, per-band alarms, exact areas, two-step model and TV minima')

# Independent checks on the post-review summaries and the claims made in the text.
u15={(r['data'],r['model'],r['metric']):tuple(float(r[k]) for k in ('estimate','lo','hi')) for r in rows('uncertainty')}
r14={(r['data'],r['model'],r['metric']):tuple(float(r[k]) for k in ('estimate','lo','hi')) for r in rows('roc')}
assert len(u15)==1050 and len(r14)==132
for d in ('pb','base'):
    for m in ('qwen','gemma','qwen9'):
        def stat15(k):return u15[d,m,k]
        def old14(k):return r14[d,m,k]
        for a,b in [('change','E0_change'),('global_E0_AM','E0_global'),('midpoint_E0_AM','E0_midpoint')]:
            for x,y in zip(stat15(a),old14(b)):close(x,y)
        assert old14('E0_matched_vs_own')[2]<0 and old14('E0_move')[1]>0
        assert old14('E0_residual')[1]<0<old14('E0_residual')[2]
        close(old14('E0_change')[0]+old14('E0_reset')[0],old14('E0_matched_vs_own')[0])
        assert stat15('global_alarm0_AT')[0]>0 and stat15('area')[2]<0
        assert (stat15('band')[1]>0)==(d=='pb') and stat15('band')[2]>0
        assert (stat15('midpoint_E_AM')[1]>0)==(d=='pb' and m=='gemma')
        for h in ('global','midpoint'):
            for arm in 'AMT':
                close(sum(stat15(h+'_'+col+'_'+arm)[0] for col in ('K','alarm0','alarm1','alarm2')),100.)
            for col in ('E','E0','K','alarm0','alarm1','alarm2'):
                z=h+'_'+col+'_'
                close(stat15(z+'AM')[0],stat15(z+'AT')[0]+stat15(z+'TM')[0])
        for q in range(1,101):
            assert stat15('q'+str(q))[1]<=stat15('q'+str(q))[2]
        a=one(rows('bands'),data=d,family=m,control='A_mean')
        close(stat15('area')[0],a['q0_100'])
        close(stat15('band')[0],a['q80_90'])
print("PASS: V15 paired ranges, calibration identities and exact integrated differences")

# V16. Compare all new refits with independent V13 estimates and V15 ranges.
ci16=rows('intervals')
assert len(ci16)==72
for d,m in cells:
    for ctrl in ['A_mean','BCE']:
        co=one(rows('contrasts'),data=d,family=m,control=ctrl)
        ar=one(rows('bands'),data=d,family=m,control=ctrl)
        ov=one(rows('overall'),data=d,model=m,control=ctrl)
        for k,y in [('auc',co['hazard_len']),('hit',ov['hit']),('blocked',ov['blocked']),('exact',ov['exact']),('area',ar['q0_100']),('band',ar['q80_90'])]:
            r=one(ci16,data=d,model=m,control=ctrl,metric=k)
            close(r['estimate'],y)
            assert float(r['lo'])<=float(r['hi'])
            if ctrl=='A_mean' and k in ('exact','band','area'):
                for name,num in zip(('estimate','lo','hi'),u15[d,m,'q85' if k=='exact' else k]):
                    close(r[name],num)
    for refname in ('A','M','mid'):
        fine=one(rows('hazard'),data=d,model=m,bands='10',denominator='risk',reference=refname)
        close(fine['exact'],float(fine['hit'])-float(fine['blocked']))
        if refname!='mid':
            assert (float(fine['clean'])<0)==(refname=='A')
            if d=='base':assert (float(fine['exact'])>0)==(refname=='A')
    for mode in ('all','risk'):
        h=[one(rows('hazard'),data=d,model=m,bands=k,denominator=mode,reference='mid') for k in ('3','10')]
        if mode=='all':close(h[0]['exact'],u15[d,m,'midpoint_E_AM'][0])
        diff=one(rows('paired'),data=d,model=m,denominator=mode,reference='mid')
        close(float(h[1]['exact'])-float(h[0]['exact']),diff['resolution_exact'])
    j=one(rows('interpolation'),data=d,model=m)
    close(j['first_mid'],r14[d,m,'E0_midpoint'][0])
    close(j['first_end'],r14[d,m,'E0_residual'][0])
    assert float(j['first_mid'])<float(j['first_mix'])<float(j['first_end'])
pilot=read('pilot')
assert pilot['problems']==20 and pilot['n']==40 and pilot['disagree']==pilot['reviewA']==6
assert pilot['line']['agree']==34 and pilot['binary']['agree']==37
assert pilot['match0']['clean']==0 and pilot['match1']['error']==2
assert sum(pilot['generators'].values())==40
ex=read('example')
assert ex['A'][0]>ex['Acut'] and max(ex['M'])<=ex['Mcut']
print('PASS: V16 refits for both controls, finer matching, pilot counts and example')
