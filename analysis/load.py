import json,os,glob,collections
A=os.path.dirname(os.path.abspath(__file__))
RUNS=[('v7a','4e0e75dea007a3d4'),('v7b','5e3ff3403b12094d'),('v7c','637f15ab5786a7b2'),('v8','12f5d61e6688d8f3'),('v9a','98445bd9d78287c'),('v9b','1239ede00d48df9c'),('v9c','56a79c3ba1b95d8c'),('mb','44f5cc26cd6e9df4')]
GROUPS=['molmo.stage_2','molmo.lab_v5','robolab.stage_2','robolab.lab_v5']
def load():
    D={}  # D[group][run] = {task: dict(succ, sub, sim, lim)}
    meta={}
    for g in GROUPS:
        D[g]={}
        for tag,sid in RUNS:
            p=os.path.join(A,'raw',f'{sid}__{g}__result.json')
            if not os.path.exists(p): continue
            d=json.load(open(p)); s=d['scores']
            st={x['task']:x for x in s.get('sim_time') or []}
            r={}
            for t,v in s['per_task'].items():
                x=st.get(t,{})
                r[t]=dict(succ=v['success_rate'],sub=v['mean_subtask_score'],trials=v['trials'],sim=x.get('sim_s'),lim=x.get('limit_s'))
            D[g][tag]=r
            meta[(g,tag)]=dict(primary=s['primary'],sr=s.get('success_rate'),unscored=s.get('unscored'),n=s['episodes'],err=d.get('error'),state=d.get('state'),started=d.get('started_at'),keys=[k for k in s if k not in('per_task','sim_time')])
    return D,meta
def short(t):
    if 'DroidTask_' in t: return t.split('DroidTask_')[1].split('/')[0]
    if t.startswith('molmospaces'):
        p=t.split('/'); return p[1][:8]+'/'+p[2].replace('Franka','').replace('DataGenConfig','DG').replace('HardBench','Hard')+'/'+p[-1]
    return t.replace('Task','')
