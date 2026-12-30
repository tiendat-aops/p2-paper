"""Render the separate E2 cohort. All scores are means of per-seed metrics."""
from pathlib import Path
import csv
from statistics import mean

def read(stem):
    with open(f'data/rq/{stem}.csv') as f:
        return list(csv.DictReader(f))

scores=read('scores')
contrasts=read('contrasts')
hist=read('historical')
pb='processbench_full'
labels={pb:'Full PB','prm800k':'PRM800K','MR':'MR-GSM8K'}
models={'Qwen':'Qwen 4B','Gemma':'Gemma 4B','Math':'Math 7B'}
def avg(rows,k):
    return mean(float(r[k]) for r in rows)
def get(m,d,l):
    return [r for r in scores if (r['model'],r['ds'],r['loss'])==(m,d,l)]
def delta(m,d,ref,rule,group='all'):
    x,=[r for r in contrasts if (r['model'],r['ds'],r['ref'],r['rule'],r['group'],r['metric'])==(m,d,ref,rule,group,'f1')]
    return '$%+.2f$ $[%.2f,%.2f]$'%tuple(float(x[k]) for k in ('point','low','high'))
def emit(name,spec,header,lines):
    body='\n'.join(lines)
    Path('tables/'+name+'.tex').write_text(r'\begin{tabular}{@{}'+spec+r'@{}}\toprule'+'\n'+header+'\n'+r'\midrule'+'\n'+body+'\n'+r'\bottomrule\end{tabular}'+'\n')
def row(cells):return ' & '.join(cells)+r' \\'
def render():
    effects=[];details=[];predict=[]
    for ds,label in labels.items():
        if effects:effects.append(r'\midrule')
        for m,name in models.items():
            if not get(m,ds,'L6'):continue
            if details:details.append(r'\addlinespace')
            for i,l in enumerate(['L3','Bal','L6']):
                rows=get(m,ds,l)
                details.append(row([label if not i else '', name if not i else '', 'Balanced' if l=='Bal' else l,
                    f"{avg(rows,'eta_u')+avg(rows,'eta_c'):.3f}"]+
                    [f'{avg(rows,k):.2f}' for k in ['zero_exact','zero_clean','zero_f1','dev_exact','dev_clean','dev_f1']]))
            for i,ref in enumerate(['Bal','L3']):
                effects.append(row([label if not i else '',name if not i else '', 'Balanced' if not i else 'L3',
                                    delta(m,ds,ref,'zero'),delta(m,ds,ref,'dev')]))
        for ref in ['Bal','L3']:
            pairs=[(r,q) for r in scores for q in scores if r['ds']==q['ds']==ds and r['model']==q['model'] and
                   r['seed']==q['seed'] and r['loss']=='L6' and q['loss']==ref]
            def count(key,sign):
                return str(sum((float(r[key])-float(q[key]))*sign*(float(r['dev_f1'])-float(q['dev_f1']))>0 for r,q in pairs))
            predict.append(row([label,'Balanced' if ref=='Bal' else ref,str(len(pairs)),count('source_eta',-1),count('source_f1',1),str(sum(float(r['dev_f1'])>float(q['dev_f1']) for r,q in pairs))]))
    emit('rq_effects','lllcc',row(['Test','Backbone','Reference','Default','Dev cutoff']),effects)
    emit('rq_components','lllr rrr rrr',r'''& & & & \multicolumn{3}{c}{Default} & \multicolumn{3}{c}{Dev cutoff} \\
\cmidrule(lr){5-7}\cmidrule(l){8-10}
Test & Backbone & Loss & $\eta$ & Exact & Clean & SolF1 & Exact & Clean & SolF1 \\''',details)
    emit('rq_prediction','llrrrr',row(['Test','Reference','Pairs',r'Lower $\eta$', 'Higher dev SolF1','Always L6']),predict)
    mr=get('Qwen','MR','L6')[0]
    values={'Excluded':read('sensitivity')[0]['excluded'],'MatchedRuns':len(read('inventory')),'MRSize':mr['n'],'MRProblems':mr['problems'],
            'MoreSeeds':', '.join(r['seed'] for r in get('Qwen',pb,'L6')[3:-1])+' and '+get('Qwen',pb,'L6')[-1]['seed'],
            'InitialDelta':delta('Qwen',pb,'Bal','dev','original'),'ExtraDelta':delta('Qwen',pb,'Bal','dev','extra'),
            'MRInitial':delta('Qwen','MR','Bal','dev','original'),'MRExtra':delta('Qwen','MR','Bal','dev','extra')}
    for ds,tag in [(pb,'PB'),('prm800k','PR')]:
        for l in ['1','3','6']:
            rows=[r for r in hist if r['run'].startswith('waveA_') and '_L'+l+'_' in r['run'] and r['ds']==ds]
            assert len(rows)==3
            values['Default'+tag+{'1':'Bce','3':'Pool','6':'Ext'}[l]]=f"{avg(rows,'zero_f1'):.2f}"
    with open('tables/values.tex','a') as f:
        for key,v in values.items():
            f.write('\n'+r'\newcommand{\res'+key+'}{'+str(v)+'}\n')
