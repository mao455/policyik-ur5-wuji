"""Independent, terminal-only application of the locked P3 criteria.
No private sample arrays leave this function.
"""
import numpy as np
from p1.geometry import norm,rotation
def score(lab,meta,d,cause):
    import torch
    out=dict(entered=False,closed=False,departed=False,lift=False,held=False,carried=False,stable=False,empty=False,unsafe=False)
    if not meta:return out
    x=torch.cat(lab.raw[15:],1)[0].cpu().numpy()
    tag=lab.contact_ix[lab.s][0].cpu().numpy()
    tags=np.repeat([m['i'] for m in meta],3)
    finger=x[:,77:]
    ok=np.isin(tag,[1,2,3])
    collision=(finger[:,~ok]>.01).any() or (finger[tags<140]>.01).any()
    out['unsafe']=bool(collision or (finger>6).any() or (abs(x[:,6:12])>1.16).any() or (abs(x[:,32:52])>4.5).any() or not np.isfinite(x).all())
    out['entered']=bool((tags==199).any())
    if not out['entered']:return out
    f1=finger[:,tag==1].max(1)>.01
    f2=finger[:,np.isin(tag,[2,3])].max(1)>.01
    touch=f1|f2
    opposed=f1&f2
    a=int(np.sum(tags<200))
    out['closed']=bool(np.sum(tags==199)>=12 and opposed[a-12:a].mean()>=.75)
    if a==len(tags):return out
    pos=x[:,59:62]
    start=lab.settled[0].cpu().numpy()
    h=(pos[:,2]-start[2])*1000
    rel=np.einsum('ij,ijk->ik',pos-x[:,52:55],rotation(x[:,55:59]))*1000
    slip=norm(rel-rel[a-1])
    out['departed']=bool(h[a:].max()>=5)
    out['empty']=not out['departed']
    b=int(np.sum(tags<332))
    c=int(np.sum(tags<456))
    out['lift']=bool(out['closed'] and np.max(h[(tags>=200)&(tags<308)])>=50 and tags[-1]>=307)
    if not out['lift']:return out
    cross=a+np.argmax(h[a:]>=50)
    out['held']=bool(tags[-1]>=331 and h[b-60:b].min()>=50 and touch[cross:b].all() and slip[a:b].max()<=15 and h[cross:b].min()>=40)
    out['carried']=bool(out['held'] and tags[-1]>=455 and h[b:c].min()>=50 and touch[b:c].all() and slip[b:c].max()<=15)
    xy=(pos[:,:2]-start[:2])*1000
    side=abs(xy@np.array([-d[1],d[0]])/.1)
    out['stable']=bool(out['carried'] and cause=='complete' and not out['unsafe'] and touch[c:].all() and h[c:].min()>=50 and slip[c:].max()<=15 and norm(xy[-30:]-1000*d[:2]).max()<=15 and side[-30:].max()<=10 and norm(pos[-30:]-pos[-1]).max()<=.005 and opposed[b:].mean()>=.9)
    return out
