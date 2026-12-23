"""Read-only post-harvest summary of diagnostic Full entries."""
from old import *
from collections import Counter
import re

def audit(k, c, r, ev):
    """Check issued commands against the allocation and the read-only result."""
    release1 = {e['tick'] for e in ev if e['skill_event']=='decision' and e.get('mode')=='release'}
    release2 = {e['tick'] for e in ev if e['skill_event']=='mesh27_control'
                and e.get('stage')=='release' and e.get('release_authorized')}
    opened = [None, None]
    count = 0
    for a in actions(k):
        t = a['tick']
        assert t == count and a['query']==t+1, (k,t,count)
        count += 1
        for j, eligible in enumerate((release1,release2)):
            if t not in eligible or opened[j] is not None:
                continue
            indices = [i for i,name in enumerate(a['names']) if name.startswith('right_finger')]
            assert len(indices)==20
            if max(abs(a['issued'][i]-a['last_command'][i]) for i in indices)>1e-6:
                opened[j] = t
    assert count <= c['allocated_steps']==1190 and c['allocated_episodes']==1
    assert r.get('n') is None or r['n']==count
    complete = r['status']=='complete'
    stop = next((e for e in ev if e['skill_event']=='independent_control_stopped'),{})
    if count<1190:
        log = (run(k)/'simulator.log').read_text(errors='replace')
        match = re.search(r'aborted at phys_step=(\d+) before policy_query_count=(\d+)', log)
        assert match and tuple(map(int,match.groups()))==(3*count,count), k
        assert stop.get('tick')==count, k
    fields = dict(allocated=c['allocated_steps'],decisions=count,record_status=r['status'],
                  strict_status=r['score']['strict_status'],stop_at=stop.get('tick'),
                  stop_reason=stop.get('reason'),open1_issued=opened[0],open2_issued=opened[1],
                  candidate=c['candidate_hash'],box_acquisition=c['parameters'].get('box_acquisition'),
                  trial_condition=c['parameters'].get('trial_condition'))
    for j in range(4):
        mask = r.get('terminal_stable_mask')
        fields['prefix_mask'+str(j+1)] = mask[j] if not complete and mask else None
    return fields

def reconcile(data):
    session = hist(274)
    experiments = lines(session/'experiments.jsonl')
    results = lines(session/'results.jsonl')
    ids = [f"G{d['card']:03d}" for d in data]
    assert len(ids)==len(set(ids))<=60
    assert len(set(e['run_id'] for e in experiments))==len(experiments)
    assert [e['id'] for e in experiments][:len(data)]==ids
    assert [e['card_id'] for e in results][:len(data)]==ids
    prev=0
    for d,c,s in zip(data,experiments,results):
        assert c['run_id']==s['run_id']==card(d['card'])['run_id']
        assert c['source_hash']==s['source_hash']==d['version']
        assert c['parameters']==s['parameters']==c['binding']['parameters']
        assert c['binding']['protocol_version']=='research-v3-diagnostic-development-replay'
        assert sha(Path(c['diagnostic_source']['path']))==c['diagnostic_source']['sha256']
        assert c['allocated_steps']==d['allocated']
        st=read(run(d['card'])/'status.json')
        assert st['started']>=prev and st['finished']>=st['started']
        prev=st['finished']
        assert 0<d['wall']<=900
    if len(data)==60:
        assert len(experiments)==len(results)==60
        assert all(card(j)['parameters']==card(273)['parameters'] for j in range(327,334))
        assert all(card(j)['candidate_hash']==card(315)['candidate_hash'] for j in range(327,334))
    for title,rows in [('all',data),('exploration',data[:53]),('frozen',data[53:])]:
        if not rows:continue
        print(title,len(rows),'layouts',len({d['layout']for d in rows}),
              'wall',round(sum(d['wall']for d in rows),2))
        print({f:sum(d[f] or 0 for d in rows) for f in ('allocated','n','decisions')})
        print({f:dict(Counter(d[f]for d in rows)) for f in ('record_status','strict_status','native','strict','Jfull','hz','intersection')})
        for i in (1,2):
            print('ball',i,'first issued opening / end mask',Counter(
                (d[f'open{i}_issued'] is not None,d[f'ball{i}_terminal']) for d in rows))
    print('short',[(d['card'],d['n'],d['decisions'],d['stop_reason']) for d in data if d['decisions']!=1190])

def flag(x):return int(bool(x))
def collect(k):
    c=card(k)
    r=rec(k)
    sc=r['score']
    ev=list(events(k))
    first=lambda f:next((v['tick'] for v in ev if f(v)),None)
    stage=lambda name:first(lambda e:e.get('mode')==name)
    each=lambda name:[x for x in ev if x['skill_event']==name]
    mesh=each('mesh27_control')
    exposure=[[f'ball{i+1}_entry',f'ball{i+1}_trial',f'ball{i+1}_held',f'ball{i+1}_release',f'ball{i+1}_terminal']for i in range(4)]
    known=sc.get('terminal_known',sc['settlement']=='complete')
    line=dict(card=k,group=c['mechanism_key'],config=c['arm'],layout=c['episodes'][0],parent=Path(c['diagnostic_source']['path']).stem,
        version=c['source_hash'],n=r.get('n'),wall=sc.get('wall_seconds'),settlement=sc.get('settlement'),terminal_known=known,
        native=sc.get('native'),strict=sc.get('strict'),Jfull=sc.get('Jfull'),hz=r.get('joint60'),intersection=0 if known else None)
    if sc.get('native') and sc.get('strict') and sc.get('Jfull')=='pass' and r.get('joint60')=='pass':line['intersection']=1
    phases=[(stage('descend'),stage('test_lift'),stage('raise'),first(lambda e:e.get('skill_event')=='transition' and e.get('next_mode')=='withdraw')),
            (stage('second_approach'),stage('second_trial_lift'),stage('second_transport_raise'),first(lambda e:e.get('skill_event')=='mesh27_control' and e.get('release_authorized'))),
            tuple(first(lambda e:e.get('skill_event')=='third_control' and e.get('stage')==a)for a in ('descend','trial','carry','release')),
            (None,)*4]
    for idx,phase in enumerate(phases):
        info=(r.get('physical_stages') or [{}]*4)[idx]
        terminal=(r['terminal_stable_mask'][idx] if r['status']=='complete' else None)
        line.update(zip(exposure[idx],(*phase,terminal)))
        line['settled_stage'+str(idx+1)]=info.get('terminal_stable') if known else None
        line['confirmed'+str(idx+1)]=(r.get('confirmations') or [None]*4)[idx]
        line['span'+str(idx+1)]=len(info.get('measured_carry_lift_spans')or [])
    box=[e.get('report')or{} for e in each('container_observation')]
    line.update(edge=sum(flag(x.get('refit'))for x in box),flow=sum(flag(x.get('first_flow_attempt'))for x in box),supported=sum(flag(x.get('first_flow_supported'))for x in box),
        trial_probe=sum(flag((x.get('closure')or{}).get('probe_used'))for x in mesh),
        exposure=sum(flag((x.get('closure')or{}).get('final_node'))for x in mesh),
        preclosure=sum(flag(((x.get('vision')or{}).get('preclosure')or{}).get('used'))for x in mesh),
        exit_event=str(next((e.get('reason')for e in ev[::-1]if e.get('skill_event') in ('independent_recovery','independent_first_failure','independent_control_stopped','third_control')and isinstance(e.get('reason'),str)),''))[:100])
    line.update(audit(k,c,r,ev))
    final=[e for e in mesh if e.get('stage')=='close' and (e.get('closure') or {}).get('final_node')]
    def at(key):
        return next((e['tick'] for e in final if e['closure'].get(key)),None)
    # Segment.step logs stage_age after advancing the phase. On the
    # transition tick that field is zero. Recover the pre-transition age
    # from the preceding event rather than filtering out successful steps.
    old_pass = None
    method = None
    previous = None
    hits = 0
    for e in final:
        cl=e['closure']
        age=e['stage_age']
        if e['phase_complete'] and age==0:
            assert previous is not None and previous['tick']+1==e['tick']
            age=previous['stage_age']+1
        hits=hits+1 if cl['measured_hand_error_rad']<0.025 else 0
        assert hits==cl['settled_policy_ticks'], (k,e['tick'],hits)
        passed=bool(hits>=3 and e['measured_arm_arrived'] and cl['command_complete']
                    and cl['response_ticks']>=3 and age>=10)
        if 'original_pass' in cl:
            assert passed==cl['original_pass'], (k,e['tick'],age)
            method='logged_and_recomputed'
        else:
            assert 'probe_used' not in cl and passed==e['phase_complete']
            method='legacy_recomputed'
        if passed and old_pass is None:
            old_pass=e['tick']
        previous=e
    if old_pass is not None:
        assert line['ball2_trial']==old_pass+1, (k,old_pass)
    line['gate_source']=method
    line.update(final_start=final[0]['tick'] if final else None,
                original_pass=old_pass,eligible=at('probe_eligible'),
                actual_probe=at('probe_used'),
                over25=sum(e['closure']['measured_hand_error_rad']>=.025 for e in final),
                close_wait=sum(not e['closure']['measured_complete'] for e in final),
                final_error_mrad=1000*final[-1]['closure']['measured_hand_error_rad'] if final else None)
    return line


def audit_attrition(data):
    """Restrict the historical diagnostic to already published scoring fields."""
    with (out/'attrition.csv').open() as stream:
        previous = list(csv.DictReader(stream))
    assert len({v['card'] for v in previous if int(v['card'])<=265})==31
    rows=[]
    for item in previous:
        k=int(item['card'])
        r=rec(k)
        stage=(r.get('physical_stages') or [{},{}])[1]
        rows.append(dict(**item,record_status=r['status'],
                         ever_20mm=None if stage.get('never_lifted20mm') is None
                         else not stage['never_lifted20mm'],
                         measured_spans=len(stage.get('measured_carry_lift_spans') or []),
                         active_delivery=False,wrong_ball='unknown',causal_gate_loss='unknown'))
    write_csv('attrition_checked',rows)
    print('G210-265 without opening',Counter((r['record_status'],r['ever_20mm'],r['measured_spans']>0)
                                             for r in rows if int(r['card'])<=265))
    print('Full old gate pass',sum(x['original_pass'] is not None for x in data))
    print('Full release pair',[(x['card'],x['open2_issued'],x['confirmed2'])for x in data if x['open2_issued']])

if __name__=='__main__':
    data=[collect(i)for i in range(274,int(sys.argv[1])+1)]
    reconcile(data)
    if len(data)==60:audit_attrition(data)
    write_csv('full',data)
    for i in data[-8:]:print(*[i[k]for k in ('card','n','flow','supported','confirmed1','confirmed2','trial_probe','exit_event')])
    for i in range(1,5):
        print(i,[sum(r['ball%d_'%i+j]is not None if j!='terminal' else flag(r['ball%d_'%i+j])for r in data)for j in ('entry','trial','held','release','terminal')])
    print('totals',len(data),sum(i['n']or 0 for i in data),sum(i['wall']or 0 for i in data),Counter(i['hz']for i in data))
