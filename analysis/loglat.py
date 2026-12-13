import re,glob,os,statistics as st,datetime as dt,sys
from load import RUNS,GROUPS,load
D,meta=load()
A=os.path.dirname(os.path.abspath(__file__))
rx=re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ router INFO flux call (\d+) \(session call (\d+)\) meas=(\S+) plan=(\d+) pad=(\d+) kept=(\d+) out=(\d+) first=(\w+) worker=(\d+)ms total=(\d+)ms')
rm=re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ molmobot_server INFO call (\d+) .* model=(\d+)ms')
rq=re.compile(r'flux_server INFO batches (\d+) items (\d+) mean_size \S+ gpu (\d+)ms/batch queue_wait (\d+)ms/item')
rs=re.compile(r'router INFO session engine=(\w+)')
print(f"{'group':16s} {'run':4s} score  t0-t1(min)  flux_sess mb_sess flux_calls  worker_med p90  pad_med p90 pad>=15%  meas_med  mb_calls mb_model_med  qwait_last")
for g in GROUPS:
    for tag,sid in RUNS:
        p=os.path.join(A,'raw',f'{sid}__{g}__policy.log')
        if not os.path.exists(p): continue
        w=[];pad=[];meas=[];ts=[];mm=[];fs=ms=0;q=None
        for line in open(p,errors='replace'):
            m=rx.match(line)
            if m:
                ts.append(m.group(1))
                if m.group(9)=='False':
                    w.append(int(m.group(10)));pad.append(int(m.group(6)))
                    try: meas.append(float(m.group(4)))
                    except: pass
                continue
            m=rm.match(line)
            if m: mm.append(int(m.group(3))); ts.append(m.group(1)); continue
            m=rs.search(line)
            if m:
                if m.group(1)=='flux': fs+=1
                else: ms+=1
                continue
            m=rq.search(line)
            if m: q=(m.group(3),m.group(4))
        if not ts: continue
        f=lambda s: dt.datetime.strptime(s,'%Y-%m-%d %H:%M:%S')
        dur=(f(ts[-1])-f(ts[0])).total_seconds()/60
        sc=meta.get((g,tag),{}).get('primary')
        pq=lambda a,qq: sorted(a)[int(qq*(len(a)-1))] if a else None
        print(f"{g:16s} {tag:4s} {100*sc:5.1f}  {ts[0][5:16]} {dur:5.0f}  {fs:5d} {ms:5d} {len(w):7d}   {pq(w,.5)} {pq(w,.9)}   {pq(pad,.5)} {pq(pad,.9)} {100*sum(1 for x in pad if x>=15)/max(1,len(pad)):5.1f}%  {pq(meas,.5)}  {len(mm):6d} {pq(mm,.5)}  {q}")
