import json,sys,subprocess,os
T,S=sys.argv[1],sys.argv[2]
for f in sorted(os.listdir(T)):
    if not f.endswith('.json'): continue
    d=json.load(open(os.path.join(T,f))); sid=d.get('id',f[:-5])
    print(sid,d.get('status'),d.get('stage'))
    for e in d.get('evals') or []:
        ep=e.get('episodes') or {}
        runs=[(r.get('started_at','')[:16],(r.get('ended_at') or '')[:16],(r.get('episodes') or {}).get('done')) for r in e.get('runs') or []]
        print('   ',e['eval'],e['status'],e.get('scores'),ep.get('done'),'/',ep.get('total'),runs)
        a=e.get('artifacts') or {}
        for k,ext in (('result','result.json'),('policy_log','policy.log'),('diagnostics','diagnostics')):
            u=a.get(k)
            if not u: continue
            out=os.path.join(S,'raw',f"{sid}__{e['eval']}__{ext}")
            if os.path.exists(out) and os.path.getsize(out)>0: continue
            rc=subprocess.run(['curl','-sS','-f','-o',out,u]).returncode
            print('      dl',k,rc,os.path.getsize(out) if os.path.exists(out) else None)
