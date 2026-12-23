"""Group by exercised mechanism. Counterfactual causality is unknown without a pair."""
from old import *
from collections import Counter
rows=list(csv.DictReader((out/'cards210.csv').open()))
mapping={'transport_selection':('outer_elbow_handoff','carry_duration'),
         'visibility':('stereo_upper_arc','current_multiscale_rim','middle_clearance_peripheral_disk','last_closed_frame'),
         'digit_support':('intermediate_tripod','index_roll_support','synchronous_rim_approach','preload_final_brake'),
         'third_target':('rolled_soccer_transfer','soccer_descent_clearance','soccer_opposing_fingers','faster_handoff_opposition'),
         'entry':('opening_transfer','connected_descent')}
reasons={'missing_current_sphere':'缺当前球像','observed_loss_of_load':'视觉判失','large_palm_relative_motion':'相对移位超限'}
evidence=[]
for r in rows:
    k=int(r['k'])
    route=next(label for label,labels in mapping.items() if r['method'] in labels)
    r.update(group=route)
    if not r['travel'] or r['auth']:continue
    note='有滑落候选' if r['slip1'] else '滑落原因未知'
    if r['terminal_stable1']=='True':
        note='滑入箱' if r['slip1'] else '未授权，终止保持后留箱'
    evidence.append(dict(card=k,route=route,layout=r['episode'],close_complete=r['accepted'],trial_command=r['move_trial_lift'],
        independent_lift=r['span1'],travel=r['travel'],first_suspension=r['loss'],first_sign=reasons.get(r['first_loss'],'未知'),
        slip_candidate=r['slip1'],stage=r['stage'],last=r['last'],reason=r['stop'],terminal=r['terminal_stable1'],result=note))
write_csv('attrition',evidence)
a=[x for x in evidence if x['card']<=265]
assert len(a)==31
print(len(a),Counter(v['first_sign']for v in a),Counter(v['result']for v in a),Counter(v['stage']for v in a))
def summary(rowset):
    return dict(cards=' '.join(r['k']for r in rowset),n=len(rowset),layouts=len(set(r['episode']for r in rowset)),
        accounted=sum(int(r['n']or 0) for r in rowset),logged=sum(int(r['queries']or 0) for r in rowset),
        **{key:sum(bool(r[key]) for r in rowset) for key in ('approach','move_close','move_trial_lift','move_transport_raise','move_transport','release','auth','move_release','third')},
        lift=sum(bool(r['span1'])for r in rowset),retained=sum(r['terminal_stable1']=='True'for r in rowset),
        unique_intervention='unknown',physical_causality='unknown')
for field in ['group','method']:
    s=[dict(label=k,**summary([r for r in rows if r[field]==k]))for k in dict.fromkeys(r[field]for r in rows)]
    write_csv('route_'+field,s)
    if field=='group':print([(r['label'],r['n'],r['accounted'],r['layouts'],r['move_close'],r['move_transport'],r['third'],r['auth']) for r in s])
