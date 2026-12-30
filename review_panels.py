"""Rebuild the paper figure and the extended data supplement from frozen scores."""
import csv,gzip
from collections import defaultdict
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from rq_tables import emit,row,pb,Path
from e3_tables import load
def draw():
    render_v2()
    curves=defaultdict(list)
    with gzip.open('data/e3/review_curves.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            curves[r['model'],r['ds'],r['loss'],r['seed']].append(tuple(float(r[k]) for k in ('x','lo','exact','hi')))
    assert len(curves)==90
    def make(path,extra):
        c=Canvas(path,pagesize=(660,410),invariant=1,pageCompression=1)
        dark='#162A43'; blue='#007672'; grey='#526880'; orange='#BB4300'
        def line(x,y,x2,y2,col,width=1,dash=()):
            c.setStrokeColor(HexColor(col));c.setLineWidth(width);c.setDash(list(dash));c.line(x,y,x2,y2)
        def label(x,y,t,size=12,bold=False,col=dark,anchor='center'):
            c.setFillColor(HexColor(col));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
            {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[anchor](x,y,t)
        def panel(left,bottom,m,d,l):
            xs=lambda x:left+(x+8)*16.5
            ys=lambda y:bottom+y*116
            series=[data for (a,b,k,s),data in curves.items() if (a,b,k)==(m,d,l) and (extra or s in ('42','1337','2026'))]
            assert len(series)==(8 if extra and d==pb else 3)
            paths=[[] for i in range(3)]
            for z in zip(*series):
                for k in range(3):
                    paths[k].append((xs(z[0][0]),ys(sum(pt[k+1] for pt in z)/len(z))))
            def trace(pts):
                p=c.beginPath();p.moveTo(*pts[0])
                for a,b in pts[1:]:p.lineTo(a,b)
                return p
            c.setFillColor(HexColor('#DDF1EF'))
            c.drawPath(trace(paths[0]+paths[2][::-1]),fill=1,stroke=0)
            for a in [0,.25,.5,.75,1]:
                line(left,ys(a),left+264,ys(a),'#B9C8D5' if a==0 else '#D8E1EA',.6)
                if left==51:label(left-7,ys(a)-3,str(int(a*100)),10,False,grey,'right')
            for a in [-8,-4,0,4,8]:
                label(xs(a),bottom-14,str(a),10,a==0,orange if a==0 else grey)
            line(xs(0),bottom,xs(0),ys(1),orange,1.1,(3,2))
            for j in [2,0,1]:
                c.setStrokeColor(HexColor(blue if j==1 else grey))
                c.setLineWidth(2.1 if j==1 else 1)
                c.setDash([] if j==1 else [4,2] if j==0 else [1,2])
                c.drawPath(trace(paths[j]),stroke=1)
            c.setFillColor(HexColor(orange));c.circle(*paths[1][800],3,fill=1,stroke=0)
            label(left,bottom+124,('ProcessBench' if d==pb else 'Hard2Verify')+'   /   '+('Balanced' if l=='Bal' else l),12,True,dark,'left')
        def page(title,sets):
            label(12,389,title,14,True,dark,'left')
            for x,txt,col,dash in [(53,'Lower',grey,(4,2)),(174,'Observed Exact',blue,()),(349,'Upper',grey,(1,2)),(483,'Dev cutoff',orange,(3,2))]:
                line(x,370,x+23,370,col,2 if col==blue else 1.2,dash)
                label(x+30,366,txt,11,False,dark,'left')
            for i,cell in enumerate(sets):panel(51+(i%2)*304,214-(i//2)*163,*cell)
            c.saveState();c.translate(14,193);c.rotate(90);label(0,0,'Exact (%)',12);c.restoreState()
            label(330,12,'Cutoff minus the fitted development cutoff (logits)',12)
            if extra:
                label(355,175,'At the development cutoff (%)',12,True,dark,'left')
                for j,t in enumerate(['Loss','Lower','Exact','Upper']):
                    label(355+67*j,151,t,11,True,grey,'left')
                for i,(m,d,l) in enumerate(sets):
                    at=[z[800] for (a,b,k,_),z in curves.items() if (a,b,k)==(m,d,l)]
                    label(355,128-23*i,'Balanced' if l=='Bal' else l,11,False,dark,'left')
                    for j in (1,2,3):
                        label(355+67*j,128-23*i,format(100*sum(z[j] for z in at)/len(at),'.2f'),11,j==2,blue if j==2 else grey,'left')
            c.showPage()
        if not extra:
            page('Qwen3.5-4B    /    Original three seeds',[('Qwen',d,l) for d in (pb,'H2V') for l in ('Bal','L6')])
        else:
            for m,title in [('Qwen','Qwen3.5-4B'),('Gemma','Gemma 3 4B'),('Math','Qwen2.5-Math-7B')]:
                for d in ([pb,'H2V'] if m!='Math' else [pb]):
                    page(title+'    /    '+('Eight seeds' if d==pb else 'Three seeds')+'    /    Mean curves, no confidence bands',[(m,d,l) for l in ('L3','Bal','L6')])
        c.save()
    make('figures/pairing-curves.pdf',False)
    make('figures/pairing-supplement.pdf',True)
    lines=[]
    for m in ['Qwen','Gemma']:
        for d,label in [(pb,'Full PB'),('H2V','Hard2Verify')]:
            r,=[r for r in load('review_delta') if (r['model'],r['ds'],r['group'],r['reference'])==(m,d,'original','Bal')]
            lines.append(row([m,label]+['$%+.2f$'%float(r[k]) for k in ('marginal','pairing','placement','deployed','dev_exact','dev_clean')]))
    emit('attribution','llrrrrrr',row(['Model','Test','Lower oracle','Gap','Cutoff','SolF1','Exact','Clean']),lines)
    sides=[r for r in load('pair_sides') if r['model']=='Qwen' and r['loss'].startswith('L6')]
    with open('tables/values.tex','a') as out:
        out.write('\n'+r'\newcommand{\resOrderedTotal}{'+format(sum(int(r[u]) for r in sides for u in ('positive','negative','joint')),',')+'}\n')
        for k,field in [('Below','negative'),('Above','positive')]:
            out.write('\n'+r'\newcommand{\resPair'+k+'}{'+format(sum(int(r[field]) for r in sides),',')+'}\n')

def render_v2():
    from fractions import Fraction as F
    from statistics import mean
    from itertools import product
    scores=load('v2_scores')
    swaps=load('v2_swaps')
    rows=[]
    for m in ['Qwen','Gemma']:
        for d,label in [(pb,'Full PB'),('H2V','Hard2Verify')]:
            def subset(data):
                return [r for r in data if r['model']==m and r['ds']==d and r['seed'] in ('42','1337','2026')]
            a=[r for r in subset(swaps) if r['reference']=='Bal']
            assert len(a)==3
            parts=[mean(float(r[k]) for r in a) for k in ('marginal','rank','placement','deployed')]
            for l in ('Bal','L6'):
                parts.append(mean(float(r['residual']) for r in subset(scores) if r['loss']==l))
            rows.append(row([m,label]+['$%+.2f$'%(100*x) for x in parts]))
    emit('rank_swap','llrrrrrr',row(['Model','Test','Marginals','Ranks','Cutoff','SolF1','Bal. residual','L6 residual']),rows)
    mass=[]
    for m,label in [('Qwen','Qwen'),('Gemma','Gemma'),('Math','Math')]:
        for d,test in [('prm800k','PRM800K'),('MR','MR-GSM8K')]:
            vals=[]
            for k in ('valid','positive','total'):
                for l in ('L3','L6'):
                    a=[float(r[k]) for r in scores if (r['model'],r['ds'],r['loss'])==(m,d,l)]
                    assert len(a)==8
                    vals.append('%.3f'%mean(a))
            mass.append(row([label,test]+vals))
    emit('heldout_mass','llrrrrrr',row(['Model','Test','Valid L3','Valid L6','Error L3','Error L6','Total L3','Total L6']),mass)
    crossing=load("v3_crossing")
    rates=[]
    for ds,label in [('prm800k','PRM800K'),('MR','MR-GSM8K')]:
        for loss in ('L3','L6'):
            group=[r for r in crossing if (r['ds'],r['loss'],r['model'])==(ds,loss,'Math')]
            assert len(group)==8
            rates.append(row([label,loss]+['%.2f'%(100*mean(float(r[k]) for r in group))
                          for k in ('mean_sig','zero_v','zero_u','zero_both','zero_exact')]))
    emit('v3_crossing','llrrrrr',row(['Test','Loss','Mean sigmoid','Error above','Early','Both','Exact']),rates)
    # Analytical distribution. w and d stand for the entire histories aw and bd.
    err={'a':8,'b':4,'aw':7,'bd':1}
    clean={'a':4,'b':5,'o':11}
    n=sum(err.values())
    assert n==sum(clean.values())
    def outcome(flags):
        e=sum(k for path,k in err.items() if path[-1] in flags and not set(path[:-1])&flags)
        a=sum(k for path,k in clean.items() if not set(path)&flags)
        return e,a,F(2*e*a,n*(e+a)) if e+a else F(0)
    def tex(f):
        return str(f.numerator)+'/'+str(f.denominator)
    rows=[]
    for roots,label in [('',r'$\varnothing$'),('a','$a$'),('ab',r'$a,b$'),('b','$b$')]:
        e,a,h=outcome(set(roots+'wd'))
        rows.append(row([label,'$%s/%s$'%(e,n),'$%s/%s$'%(a,n),'$'+tex(h)+'$']))
    emit('decision_toy','lrrr',row(['Stop at','Exact','CleanAcc','SolF1']),rows)
    sets=[{x for x,b in zip('abwdo',bits) if b} for bits in product([0,1],repeat=5)]
    full=max(outcome(f)[2] for f in sets)
    ranked=max(outcome(f)[2] for f in sets if 'b' not in f or 'a' in f)
    assert full==F(33,52) and ranked==F(72,125)
    mix=F(8,15)
    e,a=(8+4*mix)/n,1-9*mix/n
    rand=2*e*a/(e+a)
    assert e/a==F(2,3) and rand==F(76,125)
    grid=rand+F(18,25)*F(12,n*18)
    assert ranked<rand<grid==F(79,125)<full
    vals={'ToyMix':tex(mix),'ToyRand':tex(rand),'ToyGrid':tex(grid),
          'ToyTanE':tex(F(18,25)), 'ToyTanA':tex(F(8,25)), 'ToyGap':tex(F(7,250)),
          'ToyN':n,'ToyOther':clean['o'],'ToyFull':tex(full),'ToyRanked':tex(ranked),
          'ToySlope':tex(F(11,15)),'ToyRatioA':tex(F(err['a'],err['aw']+clean['a'])),
          'ToyRatioB':tex(F(err['b'],err['bd']+clean['b']))}
    with open('tables/values.tex','a') as f:
        for k,v in vals.items():
            f.write(r'\newcommand{\res'+k+'}{'+str(v)+'}\n')
