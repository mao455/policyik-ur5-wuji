"""Strict paired P4 report from allowed endpoints, pre-action q and issued targets."""
import csv,sys,json,hashlib
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
directory=Path('outputs/p4')/sys.argv[1]
rows=[json.loads(x) for x in (directory/'results.jsonl').read_text().splitlines()]
def save(file,values):
    with (directory/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in values for k in v)))
        w.writeheader()
        w.writerows(values)
def extract(r):
    z=np.load(directory/(r['case']+'.npz'))
    meta=json.loads(str(z['meta']))
    t=[i for i,m in enumerate(meta) if m.get('final')]
    q=z['q'][:,12+r['side']*20:32+r['side']*20] if meta else None
    r['trial']=next((i for i,m in enumerate(meta) if m['i']==200),None)
    r['final_count']=len(t)
    r['original_at']=next((i for i in t if meta[i]['original']),None)
    r['alternate_at']=next((i for i in t if meta[i]['alternative']),None)
    r['discord']=next((i for i in t if meta[i]['alternative']!=meta[i]['original']),None)
    r['only_gate']=sum(meta[i]['base'] and not meta[i]['original'] for i in t)
    r['over']=sum(abs(meta[i]['error'])>=.025 for i in t)
    r['axis']=Counter(meta[i]['j'] for i in t if abs(meta[i]['error'])>=.025).most_common(1)
    if t:
        ix=t[-1]
        r['tail_err_mrad']=meta[ix]['error']*1000
        r['stable_q_frames']=meta[ix]['stable']
        r['terminal_slew']=abs(z['issued'][ix,6:]-z['issued'][ix-1,6:]).max()
    v=np.array([m['relative_mm']for m in meta if 'relative_mm'in m])
    if len(v):
        r['rgb_local_mm']=np.round(v[0],2).tolist()
        r['rgb_slip_mm']=np.linalg.norm(v-v[0],axis=1).max()
    r['max_cmd']=abs(np.diff(z['issued'][:,:6],axis=0)).max() if len(meta)>1 else None
    return z['q'],z['issued'],meta
records={r['case']:extract(r) for r in rows}
save('cases.csv',rows)
groups=sorted(set(r['cell']for r in rows))
conditions=['entered','closed','departed','lift','held','carried','stable','empty','unsafe']
table=[]
for b in [-1,0,1]:
    for g in groups:
        z=[r for r in rows if r['cell']==g and (b<0 or r['transfer']==b)]
        if not z:continue
        tot=dict(transfer=b,cell=g,n=len(z),**{k:sum(int(x[k])for x in z)for k in conditions})
        tot.update(ticks=sum(r['ticks']for r in z),trial=sum(r['trial'] is not None for r in z),discord=sum(r['discord'] is not None for r in z),reasons=dict(Counter(r['reason']for r in z)))
        table.append(tot)
        if b==-1:print(g,len(z),tot['entered'],tot['trial'],tot['stable'],tot['discord'],tot['unsafe'],tot['reasons'])
save('groups.csv',table)
cases={r['case']:r for r in rows}
def compare(prefix,c1,c2):
    a,b=[prefix+'_'+c for c in (c1,c2)]
    if a not in cases or b not in cases:return None
    r,t=cases[a],cases[b]
    q,u,m=records[a]
    Q,U,M=records[b]
    n=min(len(q),len(Q))
    result=dict(family=r['family'],side=r['side'],transfer=r['transfer'],ref=a,other=b,
        q0_diff=max(abs(np.subtract(r['q0'],t['q0']))),estimate_diff=None if r['estimate'] is None or t['estimate'] is None else float(np.linalg.norm(np.subtract(r['estimate'],t['estimate']))),
        initial_rgb_equal=r.get('rgb_hash')==t.get('rgb_hash'),common=n,rescue=int(t['stable'] and not r['stable']),damage=int(r['stable'] and not t['stable']))
    if n:
        e=np.abs(u[:n]-U[:n]).max(1)
        f=np.abs(q[:n]-Q[:n]).max(1)
        first=next(iter(np.where(e>1e-7)[0]),None)
        result['first_q_drift']=next(iter(np.where(f>1e-6)[0]),None)
        result['first_observed_change']=next((k for k in range(n) if m[k].get('rgb_center')!=M[k].get('rgb_center')),None)
        test=n if first is None else int(first)
        result.update(first=first,q_before_max=f[:min(n,test+1)].max(),cmd_before_max=e[:test].max() if test else None)
        if first is not None:
            j=np.argmax(abs(u[test]-U[test]))
            result.update(axis=j,issued_ref=u[test,j],issued_other=U[test,j],max_change=e[test])
    return result
pairs=[('A0','B0'),('C0','D0'),('A0','C0'),('B0','D0'),('A1','B1'),('C1','D1'),('A1','C1'),('B1','D1'),('C0','E0')]+[(g+'0',g+'1') for g in 'ABCD']
checks=[compare(p,i,j)for p in sorted(set(r['case'].split('_')[0] for r in rows)) for i,j in pairs]
save('prefixes.csv',[r for r in checks if r])
effects=[]
rng=np.random.default_rng(900731)
for b in [-1,0,1]:
    for metric in ('stable','closed','lift','held','entered','empty'):
        for i,j in pairs+[('A0B0','C0D0'),('A1B1','C1D1')]:
            delta=defaultdict(list)
            for key,r in cases.items():
                if r['cell']!=i[:2] or (b>=0 and r['transfer']!=b):continue
                names=[i,j] if len(i)==2 else [i[:2],i[2:],j[:2],j[2:]]
                items=[cases.get(key.split('_')[0]+'_'+name)for name in names]
                if None in items:continue
                vals=[int(z[metric]) for z in items]
                v=vals[1]-vals[0] if len(vals)==2 else vals[3]-vals[2]-vals[1]+vals[0]
                delta[r['family']].append(v)
            if not delta:continue
            diff=np.asarray([np.mean(k)for k in delta.values()])
            entries=np.concatenate(list(delta.values()))
            ci=np.percentile(rng.choice(diff,(20000,len(diff))).mean(1),[2.5,97.5])
            effects.append(dict(transfer=b,outcome=metric,contrast=j+'-'+i,layouts=len(diff),n=len(entries),rescued=sum(entries>0) if len(i)==2 else '',damaged=sum(entries<0) if len(i)==2 else '',delta_pp=100*diff.mean(),lo=100*ci[0],hi=100*ci[1]))
save('effects.csv',effects)
print('total',len(rows),'ticks',sum(r['ticks'] for r in rows),'elapsed',round(sum(r['elapsed'] for r in rows),2))
