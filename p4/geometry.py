"""Geometry-only reconstruction. No old action tables or object mesh."""
import numpy as np
from scipy.optimize import least_squares
from functools import lru_cache
from p3.hand import load, shape
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
RADIUS=21.27
TILT=np.array([-.89544876,-.30504709,-.32421875])
def view(s,g):
    y=1-2*s
    up=np.array([-1.,0,0]) if g else TILT.copy()
    k=np.array([79,21,121]) if g else np.array([69.06194,36.56678,129.53939])+7.35*up
    return k*[1,y,1],up*[1,y,1]
def bounds(s):
    return np.array([j[-1] for j in load(s)[1] if j[-1] is not None])
def finger(s,i,q):
    return [np.array(v)*1000 for v in shape(s,i,q).values()]
def distances(s,i,q,k,up):
    f=finger(s,i,q)
    a=np.vstack(f)-k
    b=f[-1]-k
    return np.array([np.linalg.norm(a,axis=1).min()-RADIUS,(a@up).min()+RADIUS,np.linalg.norm(b,axis=1).min()-RADIUS])
@lru_cache(None)
def grasp(s,g,h):
    k,up=view(s,g if not h else 1)
    y=1-2*s
    neutral=np.zeros(20)
    neutral[0]=.1
    ends=neutral.copy()
    opens=neutral.copy()
    goals=[]
    for i in range(1,4):
        ids=slice(4*(i-1),4*i)
        b=bounds(s)[ids]
        lo,hi=b[:,0]+.025,b[:,1]-.025
        seed=np.array([1.48,0,0,0] if i==1 else [.95,.12*y if i==2 else 0,.35,.25])
        # Three opposing pad directions, lowered by a fraction of a nominal radius.
        direc=np.array([[0,.24*y,-1],[0,.54*y,.84],[0,-.66*y,.75]][i-1])
        direc-=up*(direc@up)
        direc/=np.linalg.norm(direc)
        depth=.25 if h else .35
        direc=direc*np.sqrt(1-depth**2)-depth*up
        def cost(q):
            faces=finger(s,i,q)
            cloud=np.vstack(faces)-k
            tip=faces[-1]-k
            gap=np.linalg.norm(cloud,axis=1).min()-RADIUS
            h0=(cloud@up).min()+RADIUS
            dist=np.linalg.norm(tip,axis=1)
            closest=tip[dist.argmin()]
            prior=.8 if h else .45
            return np.r_[.25*(tip.mean(0)-direc*(RADIUS+4)),
                       .45*(closest@up+depth*RADIUS),dist.min()-RADIUS+(3.0 if h else 1.75),
                       1.5*min(0,gap+(4.0 if h else 2.3)),4*min(0,h0-7),prior*(q-seed)]
        trials=[seed,([1.54,0,-.22,-.35] if i==1 else [1,.14*y if i==2 else 0,.25,.18])]
        if not h:trials.append([.8,.05,.4,.3] if i==1 else [.7,.1*y,.45,.5])
        qs=[least_squares(cost,np.clip(v,lo,hi),bounds=(lo,hi),max_nfev=55,diff_step=.0001).x for v in trials]
        closed=min(qs,key=lambda q:np.linalg.norm(cost(q)))
        ends[ids]=closed
        def diff(q):return distances(s,i,q,k,up)
        if h:
            # Two thumb coordinates, one flexion coordinate per opposing finger.
            mask=np.array([1,2]) if i==1 else np.array([0])
            def opening(a):
                q=closed.copy()
                q[mask]=a
                return q
            def oc(a):
                gap,floor,_=diff(opening(a))
                return np.r_[gap-10,4*min(0,floor-7),2*(a-closed[mask])]
            start=closed[mask]-(np.array([.06,.23]) if i==1 else .20)
            a=least_squares(oc,np.clip(start,lo[mask],hi[mask]),bounds=(lo[mask],hi[mask]),max_nfev=50).x
            op=opening(a)
        else:
            def oc(q):
                gap,floor,tip=diff(q)
                return np.r_[gap-11,5*min(0,floor-7),3*(q-closed)]
            op=least_squares(oc,np.clip(closed-[.14,0,.10,.08],lo,hi),bounds=(lo,hi),max_nfev=50).x
        opens[ids]=op
        goals.append([diff(op),diff(closed)])
    if h:
        curve=np.arange(1,21)/20
        u=curve**2*(3-2*curve)
        steps=opens+u[:,None]*(ends-opens)
    else:
        steps=np.tile(opens,(4,1))
        for i in (1,2,3):
            ix=slice(4*i-4,4*i)
            line=np.linspace(opens[ix],ends[ix],101)
            f=np.array([distances(s,i,v,k,up)[2] for v in line])
            start=0
            for n,goal in enumerate([6,3,1]):
                start+=abs(f[start:]-goal).argmin()
                steps[n,ix]=line[start]
        steps[-1]=ends
    return neutral,opens,ends,steps,np.array(goals)
if __name__=='__main__':
    for s in range(2):
        for g,h in [(0,0),(0,1),(1,0),(1,1)]:
            neutral,opens,ends,steps,info=grasp(s,g,h)
            k,up=view(s,g)
            print(s,g,h,'open',opens[:12].round(3),'closed',ends[:12].round(3),'gap floor tip',np.array([[distances(s,i,a[i*4-4:i*4],k,up)for a in [opens,ends]]for i in (1,2,3)]).round(2))

