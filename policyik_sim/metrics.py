"""Deterministic single-attempt PolicyIK scoring (20 Hz)."""
import csv, json, sys, shutil, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
A=Path('artifacts')
TAIL=20
levels={'basic':[10,2],'medium':[5,1],'strict':[1,.2]}
def errors(a,b):
    def rot(x):return Rotation.from_quat(np.roll(x[...,3:].reshape(-1,4),-1,1))
    diff=rot(a).inv()*rot(b)
    return np.stack((np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)*1000,np.rad2deg(diff.magnitude()).reshape(a.shape[:-1])),axis=-1)
def metrics(z):
    t=z['traj']
    assert t.shape[1:]==(107,33)
    goals=np.broadcast_to(z['goal'][:,None,:],t[:,:,12:19].shape)
    bad=~(np.isfinite(t).all((1,2))&np.isfinite(z['diag']).all(1))
    e=np.full(t.shape[:2]+(2,),np.inf)
    e[~bad]=errors(t[~bad,:,12:19].astype(float),goals[~bad].astype(float))
    d0=errors(z['initial'],z['goal'])
    drift=np.full_like(d0,np.inf)
    drift[~bad]=errors(t[~bad,-TAIL-1,12:19],t[~bad,-1,12:19])
    avg=e[:,-TAIL:].mean(1)
    first=(e<=levels['basic']).all(2)
    times=np.where(first.any(1),(first.argmax(1)+1)/20,np.nan)
    out={'pair':np.arange(len(e))//2,'side':np.where(np.arange(len(e))%2,'left','right'),
         'start_mm':d0[:,0],'start_deg':d0[:,1],'mean_mm':avg[:,0],'mean_deg':avg[:,1],
         'entry_s':times,'drift_mm':drift[:,0],'drift_deg':drift[:,1],'invalid':bad}
    for level,(p,r) in levels.items():
        hit=(e<=[p,r]).all(2)
        out[level+'_mean']=(avg<=[p,r]).all(1)
        out[level+'_hold']=hit[:,-TAIL:].all(1)
        out[level+'_ever']=hit.any(1)
    for i,key in enumerate(['delta_clip','limit_clip','v1','v2','v3','v4','v5','v6','inactive','finger','limit_excess']):
        out[key]=z['diag'][:,i]/(107 if i<2 else 1)
    return out

def table(file,records):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
def analyze(name):
    z=np.load(A/(name+'.npz'))
    d=metrics(z)
    n=len(d['pair'])
    assert n==(2048 if name=='test' else 512)
    table(A/(name+'.csv'),[dict(zip(d,row)) for row in zip(*d.values())])
    result={}
    fields=[k for k in d if k.startswith(tuple(levels))]
    for side in ('left','right','all'):
        idx=(d['side']==side) if side!='all' else np.ones(n,bool)
        count=lambda mask:{'n':int(mask.sum()),**{k:int(d[k][mask].sum()) for k in fields}}
        stats=count(idx)
        for key in ('mean_mm','mean_deg','entry_s','drift_mm','drift_deg'):
            values=d[key][idx]
            stats[key]=np.nanpercentile(values,[50,90,95]).tolist() if np.isfinite(values).any() else None
        stats['miss']=int(np.isnan(d['entry_s'][idx]).sum())
        stats['avg_errors']=[float(d[k][idx].mean()) for k in ('mean_mm','mean_deg')]
        stats['invalid']=int(d['invalid'][idx].sum())
        stats['peak']=dict(zip(list(d)[-11:],z['diag'][idx].max(0).astype(float).tolist()))
        stats['speed_exceed_1e-4']=int((z['diag'][idx,2:8]>1.0001).any(1).sum())
        stats['limit_violations']=int((d['limit_excess'][idx]>0).sum())
        stats['clip_fraction']=float(d['delta_clip'][idx].mean())
        for group,mask in dict(near=d['start_mm']<300,mid=(d['start_mm']>=300)&(d['start_mm']<800),far=d['start_mm']>=800,
                               small=d['start_deg']<60,moderate=(d['start_deg']>=60)&(d['start_deg']<150),large=d['start_deg']>=150).items():
            stats[group]=count(idx&mask)
        result[side]=stats
    result['pairs_both_left_right_neither']={}
    for key in fields:
        r,l=d[key].reshape(-1,2).T
        result['pairs_both_left_right_neither'][key]=[int(x.sum()) for x in (r&l,l&~r,r&~l,~r&~l)]
    (A/(name+'.json')).write_text(json.dumps(result,indent=2))
    print(name,*[(s,result[s]['basic_mean'],result[s]['basic_hold'],result[s]['mean_mm'][0],result[s]['mean_deg'][0]) for s in ['left','right']])
    return result

def select(freeze):
    records=[]
    scores={}
    for p in sorted(A.glob('val*.npz'),key=lambda x:int(x.stem[3:])):
        k=int(p.stem[3:])
        r=analyze(p.stem)
        for s in ('left','right'):
            x=r[s]
            records.append(dict(epoch=k,steps=k*98304,side=s,mean=x['basic_mean'],hold=x['basic_hold'],
                                ever=x['basic_ever'],n=x['n'],mm=x['mean_mm'][0],deg=x['mean_deg'][0]))
        if k:
            scores[k]=(min(r[s]['basic_hold'] for s in ('right','left')),r['all']['basic_mean'],
                       -sum(np.array(r['all']['avg_errors'])/[10,2]))
    table(A/'validation.csv',records)
    if scores:
        best=max(scores,key=scores.get)
        print('best',best,scores[best])
        if freeze:
            assert not (A/'test.npz').exists()
            path=A/f'actor{best}.pt'
            shutil.copyfile(path,A/'best.pt')
            (A/'frozen.json').write_text(json.dumps(dict(epoch=best,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scores=scores),indent=2))
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name in ('select','freeze'):select(name=='freeze')
        else:analyze(name)

