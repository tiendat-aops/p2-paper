"""Render E3 from locked comparisons and separate post-hoc diagnostic files."""
from rq_tables import row,emit,avg,Path,csv,pb
import json

def load(name):
    with open('data/e3/'+name+'.csv') as f:
        return list(csv.DictReader(f))

def render():
    audit=load('summary')
    design=json.loads(Path('data/e3/design.json').read_text())
    count=json.loads(Path('data/e3/filter.json').read_text())
    fmt=lambda a,k: f'{avg(a,k):.2f}'
    pct=lambda a,k: f'{100*avg(a,k):.2f}'
    vals={'ExternalN':count['keep'],'ExternalRaw':count['total'],'ExternalOverlap':count['overlap'],
          'ExternalLength':count['length'],'ExternalProblems':design['primary_problems'],
          'ExternalClean':audit[-1]['clean_n'],'ExternalPairs':f"{design['control_pairs']:,}",
          'ExternalRuns':sum(r['ds']=='H2V' for r in audit)}
    results=[]; detail=[]
    for m in ('Qwen','Gemma'):
        scores=load(m+'_scores')
        diffs=load(m+'_contrasts')
        if results: results.append(r'\midrule')
        for i,l in enumerate(['L3','Bal','L6']):
            group=[r for r in scores if r['loss']==l]
            results.append(row([m if not i else '', 'Balanced' if l=='Bal' else l]+
                               [fmt(group,k) for k in ('dev_exact','dev_clean','dev_solf1','zero_solf1','pair','joint_zero')]))
        for ref in ('Bal','L3'):
            for rule in ('zero','dev','pair'):
                q,=[r for r in diffs if r['rule']==rule and r['reference']==ref]
                vals[m+('Pool' if ref=='L3' else ref)+rule.capitalize()]='$%+.2f$ $[%.2f,%.2f]$'%tuple(float(q[k]) for k in ('point','low','high'))
        for ds,name in [(pb,'Full PB'),('H2V','Hard2Verify')]:
            group=[r for r in audit if (r['model'],r['ds'],r['loss'])==(m,ds,'L6') and r['seed'] in ('42','1337','2026')]
            detail.append(row([m,name]+[pct(group,k) for k in ('lower','oracle_min','oracle','oracle_max','dev','first_clean')]))
    pair=load('pairs')
    vals['FlipCount']=round(sum(float(r['prefix_flip'])*design['control_pairs'] for r in pair))
    vals['FlipTotal']=f"{len(pair)*design['control_pairs']:,}"
    emit('external','llrrrrrr',row(['Backbone','Loss','Exact','Clean','SolF1','SolF1 at zero','Pair','Joint at zero']),results)
    emit('coupling','llrrrrrr',row(['Backbone','Test',r'$B_\eta$',r'$H_-^*$',r'$H^*$',r'$H_+^*$','Deployed','First alarm']),detail)
    with open('tables/values.tex','a') as f:
        for k,v in vals.items():
            f.write('\n'+r'\newcommand{\res'+k+'}{'+str(v)+'}\n')
