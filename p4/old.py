import os,time,fcntl,datetime,subprocess,json,hashlib
from pathlib import Path
lab=Path('runs/lab')
root=lab/'studies/golf27'
def read(f):return json.loads(f.read_text()) if f.exists() else {}
def lines(f):return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
def hist(k):
 return next(s for s in [root,*list((root/'sessions').glob('*'))] if (s/f'cards/G{k:03d}.json').is_file())

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def card(k):return read(hist(k)/f'cards/G{k:03d}.json')
def rec(k):return read(hist(k)/'records'/f'golf27_G{k:03d}.json')
def run(k):return lab/'runs'/card(k)['run_id']

import numpy as np,csv,sys
out=Path('../policyik-ur5-wuji/outputs/p4')
def events(k):
    for line in (run(k)/'policy.log').open():
        if line.startswith('{"skill_event"'):
            try:yield json.loads(line)
            except ValueError:pass
def actions(k):
    for line in (run(k)/'audit/decisions.jsonl').open():
        yield json.loads(line)
def first(items,key):
    return next((e['tick'] for e in items if key(e)),None)
def write_csv(key,rows):
    if not rows:return
    with (out/(key+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(i for r in rows for i in r)))
        writer.writeheader()
        writer.writerows(rows)
def process(k,gate):
    c=card(k)
    rec0=rec(k)
    histrow=dict(k=k,method=c.get('mechanism_key'),version=c['source_hash'][:12],episode=c['episodes'][0],parent=Path((c.get('diagnostic_source') or {}).get('path','')).stem)
    if not rec0:return histrow
    sc=rec0['score']
    histrow.update(n=rec0.get('n'),wall=sc.get('wall_seconds'),status=sc.get('settlement'),native=sc.get('native'),strict=sc.get('strict'),Jfull=sc.get('Jfull'),hz=rec0.get('joint60'))
    for j,t in enumerate(rec0.get('confirmations') or []):
        histrow['confirm'+str(j)]=t
    for j,p in enumerate(rec0.get('physical_stages') or []):
        for key in ['entry','status','terminal_stable','never_lifted20mm']:
            histrow[key+str(j)]=p.get(key)
        spans=p.get('measured_carry_lift_spans') or []
        histrow['span'+str(j)]=spans[0]['start'] if spans else None
        slips=p.get('slip_candidates') or []
        histrow['slip'+str(j)]=slips[0]['tick'] if slips else None

    if not (run(k)/'policy.log').is_file():return histrow
    events0=list(events(k))
    ev=[e for e in events0 if e.get('skill_event')=='mesh27_control']
    for name in ('approach','close','trial_lift','transport_raise','transport','release','withdraw'):
        histrow[name]=first(ev,lambda e:e.get('stage')==name)
    histrow.update(held=first(ev,lambda e:e.get('stage') in ('trial_lift','transport_raise','transport') and e.get('held_witness')),
        travel=first(ev,lambda e:e.get('stage') in ('transport_raise','transport')),
        auth=first(ev,lambda e:e.get('release_authorized')),finish=first(ev,lambda e:e.get('status')=='finished'),
        accepted=first(ev,lambda e:e.get('stage')=='close' and e.get('phase_complete')),
        third=first(events0,lambda e:e.get('skill_event')=='third_control'),
        descent=first(events0,lambda e:e.get('skill_event')=='descent_choice'))
    closing=[e for e in ev if e.get('stage')=='close' and e.get('closure')]
    histrow['check']=len(closing)
    histrow['max_count']=max([e['closure'].get('settled_policy_ticks',0) for e in closing] or [0])
    histrow['gate_all']=first(closing,lambda e:e['closure'].get('measured_complete'))
    lost=[e for e in ev if e.get('stage') in ('transport_raise','transport','release') and not e.get('held_witness') and not e.get('release_authorized')]
    histrow['loss']=lost[0]['tick'] if lost else None
    histrow['first_loss']=(lost[0].get('holding') or {}).get('reason') if lost else None
    histrow['abort']=first(ev,lambda e:e.get('status')=='aborted')
    if ev:
        last=next((e for e in ev if e.get('status')=='aborted'),ev[-1])
        histrow.update(stage=last.get('stage'),stop=last.get('reason') or last.get('status'),last=last.get('tick'))
    if not (run(k)/'audit/decisions.jsonl').is_file():return histrow
    act={r['tick']:r for r in actions(k)}
    histrow['queries']=len(act)
    t0=histrow.get('auth')
    for phase in ['close','trial_lift','transport_raise','transport','release','withdraw']:
        rows=[act[e['tick']]for e in ev if e.get('stage')==phase and e.get('tick') in act]
        def delta(r):
            ix=[j for j,n in enumerate(r['names']) if n.startswith('right_finger')==(phase in ('close','release')) and not n.startswith(('left_','L_arm_'))]
            return np.max(np.abs(np.array(r['issued'])[ix]-np.array(r['last_command'])[ix]))
        histrow['move_'+phase]=first(rows,lambda r:delta(r)>1e-6)
    histrow['real_close']=first(closing,lambda e:e.get('changed'))
    for e in closing:
        if e['tick'] not in act:continue
        r=act[e['tick']]
        cl=e['closure']
        ix=[j for j,name in enumerate(r['names']) if name.startswith('right_finger')]
        if not ix:continue
        x=np.array(r['q'])[ix]
        prev=np.array(r['last_command'])[ix]
        issued=np.array(r['issued'])[ix]
        j=abs(x-prev).argmax()
        gate.append(dict(k=k,t=e['tick'],node=e.get('cartesian_node'),final=cl.get('final_node'),age=e.get('stage_age'),
            axis=r['names'][ix[j]],error=x[j]-prev[j],measured=x[j],prev=prev[j],issued=issued[j],
            m=cl.get('measured_hand_error_rad'),m_node=cl.get('node_hand_error_rad'),count=cl.get('settled_policy_ticks'),node_count=cl.get('node_settled_policy_ticks'),
            command=cl.get('command_complete'),response=cl.get('response_ticks'),arrived=e.get('measured_arm_arrived'),complete=e.get('phase_complete'),trial=histrow['trial_lift']))
    return histrow
if __name__=='__main__':
    low,high=map(int,sys.argv[1:3])
    rows=[];gate=[]
    for k in range(low,high+1):
        try:rows.append(process(k,gate))
        except Exception as e:
            import traceback
            print(k,type(e).__name__,traceback.extract_tb(e.__traceback__)[-1].lineno)
            raise
    write_csv('cards'+str(low),rows)
    write_csv('ticks'+str(low),gate)
    for a,b in [(low,min(265,high)),(max(low,266),high)]:
        x=[r for r in rows if a<=r['k']<=b]
        print(a,b,len(x),sum(r.get('n') or 0 for r in x),len(set(r['episode']for r in x)))
        print({key:sum(r.get(key)!=None for r in x)for key in ['confirm0','close','gate_all','trial_lift','travel','transport','auth','move_release','finish','confirm1','third']})
