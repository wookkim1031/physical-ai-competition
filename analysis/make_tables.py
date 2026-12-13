import re,os,json,statistics as st,collections
from load import *
D,meta=load()
R='../modal_rl/bundle/results_1212/'
def summ(f):
    d={}
    for l in open(R+f):
        m=re.match(r'(\S+)\s+(\d+)/(\d+)\s*(.*)',l)
        if m and m.group(1)!='TOTAL': d[m.group(1)]=(int(m.group(2)),int(m.group(3)),m.group(4).strip())
    return d
v2=summ('6440917.summary.txt'); v3={}
for j in ('6441232','6441233','6441234','6441235'): v3.update(summ(j+'.summary.txt'))
v4=collections.defaultdict(lambda:[0,0])
for l in open(R+'6473552.out',errors='replace'):
    if l.startswith('EPISODE '):
        e=json.loads(l[8:]); v4[e['task']][1]+=1; v4[e['task']][0]+=bool(e['success'])
def sc(g,r,t):
    x=D[g][r].get(t) if r in D[g] else None
    if x is None: return None
    return x['sub'] if g=='robolab.stage_2' else x['succ']
def fmt(g,r,t):
    v=sc(g,r,t)
    if v is None: return 'n/a'
    if g=='robolab.stage_2': return f"{v:.2f}"+('' if D[g][r][t]['succ']==1 or v<1 else '(ns)')
    return '1' if v==1 else '0'
ORDER=['v7a','v7b','v7c','v8','v9a','v9b','v9c','mb']
out=[]
for g in GROUPS:
    n=len(D[g]['v7a'])
    out.append(f"\n### {g} ({n} episodes, 1 trial each)\n")
    extra=' expert v2 (x/4) | expert v3 (x/12) | expert v4 fixtest | v9 demos (approx) |' if g=='robolab.stage_2' else ''
    out.append('| task | limit s | '+' | '.join(ORDER)+' | FLUX mean (v7x3) | class |'+extra)
    out.append('|'+'---|'*(len(ORDER)+4+(4 if extra else 0)))
    rows=[]
    for t in sorted(D[g]['v7a']):
        xs=[sc(g,r,t) for r in ('v7a','v7b','v7c')]; allf=[sc(g,r,t) for r in ORDER[:-1] if sc(g,r,t) is not None]
        m=st.mean(xs)
        cls='always fails (FLUX/all runs)' if max(allf)==0 else ('always solved' if min(allf)==1 else ('partial, stable' if g=='robolab.stage_2' and len(set(allf))==1 else 'flaky'))
        if g=='molmo.stage_2': cls=cls.replace(' (FLUX/all runs)','')
        ex=''
        if extra:
            k=t
            a=v2.get(k); b=v3.get(k); c=v4.get(k)
            fa=(f"{a[0]}/{a[1]}"+(' skip' if a[1]==0 else '')) if a else 'not run'
            fb=(f"{b[0]}/{b[1]}"+(' skip' if b[1]==0 else '')) if b else ('not run' if not a else 'not run (timeout)' if k=='ToolsPickingAllHammersTask' else 'not run')
            fc=f"{c[0]}/{c[1]}" if c else '-'
            dem=(a[0] if a else 0)+(b[0] if b else 0)
            ex=f" {fa} | {fb} | {fc} | {dem if (a or b) else 0} |"
        lim=D[g]['v7a'][t]['lim']
        rows.append((m,f"| {short(t)} | {lim:.0f} | "+' | '.join(fmt(g,r,t) for r in ORDER)+f" | {m:.2f} | {cls} |"+ex))
    for _,r in sorted(rows,key=lambda x:x[0]): out.append(r)
    out.append('| **group score %** | | '+' | '.join(f"**{100*meta[(g,r)]['primary']:.1f}**" if (g,r) in meta else 'pending' for r in ORDER)+' | | |'+(' | | | |' if extra else ''))
open('tables.md','w').write('\n'.join(out)+'\n')
# demo'd-task headroom
g='robolab.stage_2'
dem=[t for t in D[g]['v7a'] if (v2.get(t,(0,))[0]+v3.get(t,(0,))[0])>0]
nod=[t for t in D[g]['v7a'] if t not in dem]
h=lambda ts: sum(1-st.mean([sc(g,r,t) for r in ('v7a','v7b','v7c')]) for t in ts)
print('stage_2 tasks with demos',len(dem),'lost task-points there (v7 mean)',round(h(dem),2),'| without demos',len(nod),'lost',round(h(nod),2))
print('in b40 but zero demos:',[short(t) for t in D[g]['v7a'] if (t in v2 or t in v3) and t not in dem])
print(sorted((round(1-st.mean([sc(g,r,t) for r in ('v7a','v7b','v7c')]),2),short(t)) for t in dem if st.mean([sc(g,r,t) for r in ('v7a','v7b','v7c')])<1)[::-1])
