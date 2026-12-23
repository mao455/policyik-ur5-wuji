"""Replay the legal final-node observation gate on archived Full decisions."""
from old import *
from probe import ContactProbe
from collections import Counter
samples=[]
for k in range(210,275):
    ev=[r for r in events(k) if r['skill_event']=='mesh27_control' and r.get('stage')=='close' and r.get('closure')]
    final=[r for r in ev if r['closure'].get('final_node')]
    if not final:continue
    act={r['tick']:r for r in actions(k)}
    last=act[final[-1]['tick']]
    ids=[j for j,name in enumerate(last['names']) if name.startswith('right_finger')]
    groups={i:[n for n,j in enumerate(ids) if last['names'][j].startswith('right_finger%d_'%i)]for i in (1,2,3)}
    goal=np.array(last['issued'])[ids]
    start=np.array(act[ev[0]['tick']]['q'])[ids]
    gate=ContactProbe()
    proposed=None
    passed=None
    why=Counter()
    worst=0
    for e in final:
        t=e['tick']
        r=act[t]
        m=e['closure']
        obs=e.get('grasp_observation') or {}
        q=np.array(r['q'])[ids]
        error=abs(q-goal).max()
        worst=max(worst,abs(error-m['measured_hand_error_rad']))
        base=bool(e['measured_arm_arrived'] and m['command_complete'] and e['stage_age']>=10 and m['response_ticks']>=3)
        ok,reason=gate.observe(t,q,np.array(r['last_command'])[ids],goal,start,groups,obs.get('template_error_m'),base)
        if e.get('phase_complete'):passed=t
        if ok and proposed is None:proposed=t
        why[reason]+=1
    samples.append(dict(k=k,pass_at=passed,probe_at=proposed,eligible=bool(proposed and not passed and worst<1.e-5),residual=worst,reason=dict(why)))
write_csv('probe_shadow',samples)
print('prospective',len(samples),sum(i['eligible'] for i in samples),'changed',sum(i['probe_at'] is not None and i['pass_at'] and i['probe_at']<i['pass_at'] or False for i in samples))
print([(r['k'],r['probe_at'],r['reason'])for r in samples if not r['pass_at']])

