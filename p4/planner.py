"""Input-only path planner. Caller supplies five RGB views and a measured q."""
import numpy as np
from .geometry import view, grasp, distances, bounds
from .gate import whitelist
from p1.geometry import fk, home, solve, orientation, Rot, norm, limits, balls, groups, clouds
from p2 import vision
from functools import lru_cache
from types import SimpleNamespace

# Limit image processing to the permitted nominal intrinsics and round size prior.
vision.extent=np.zeros((5,3))
vision.extent[2,:]=.03339
vision.extent[3,:]=.02127
def estimate(packet,s):
    try:
        obs=whitelist(packet)
        if len(obs.rgb)!=5 or any(im.shape!=(480,640,3) or im.dtype!=np.uint8 or im.std()<1 for im in obs.rgb.values()):return None
        a,_=vision.single(obs.rgb['cam_overhead'],3,s)
        if a is None:return None
        p,info=vision.fit(obs.rgb,obs.q[:12].reshape(2,6),3,a)
        if p is None or not np.isfinite(p).all():return None
        return p
    except (ValueError,KeyError,IndexError,TypeError):return None
def config(s,g,h):
    k,up=view(s,g)
    neutral,op,end,nodes,info=grasp(s,g,h)
    ix=np.arange(3)
    audit=np.array([[distances(s,i+1,a[i*4:i*4+4],k,up)for a in [op,*nodes]] for i in ix])
    if audit[:,:,1].min()<5 or audit[:,0,0].min()<5 or audit[:,:,0].min()<-5:return None
    return neutral,op,end,nodes
def plan(q,p,s,g,pref,d):
    k,up=view(s,g)
    if g:
        offsets=np.array([0,15,-15,45,-45,90,-90,180])
        R=orientation(pref+offsets)
    else:
        offsets=np.arange(-180,180,11.25)
        offsets=offsets[np.argsort(abs(offsets))]
        # choose local horizontal axes around the specified gravity direction
        z=np.cross(up,[0.,1,0])
        z=z/norm(z)
        basis=np.stack([np.cross(z,up),z,up])
        R=Rot.from_euler('z',np.deg2rad(pref+offsets)).as_matrix()@basis
    n=len(R)
    c=p-R@(k/1000.)
    pre=c+[0,0,.040 if g else .10]
    lift=c+[0,0,.082]
    end=lift+d
    side=np.full(n,s)
    seeds=np.array([q,home[s]+[0,0,0,0,0,2.6],home[s]-[0,0,0,0,0,2.6],q+[0,.9,-1.8,.9,0,0]])
    seed=np.repeat(seeds,n,axis=0)
    side=np.tile(side,4)
    rot=np.tile(R,(4,1,1))
    allq=[];error=0
    for target in [pre,c,lift,end]:
        P=np.tile(target,(4,1))
        ans=solve(seed,side,P,rot,32 if not allq else 15)
        F=fk(ans,side)[:,7]
        e=norm(F[:,:3,3]-P)+.25*Rot.from_matrix(F[:,:3,:3]@rot.transpose(0,2,1)).magnitude()
        error=np.maximum(error,e)
        allq.append(ans)
        seed=ans
    path=np.array(allq)
    length=np.max(abs(path[0]-q),axis=1)
    extra=np.max(abs(np.diff(path,axis=0)),axis=(0,2))
    best=length+.3*norm(path[0]-q)+extra*2+np.tile(abs(offsets),4)*.7/180+100*(error>.002)+10*(extra>.7)
    for i in np.argsort(best):
        if error[i]>.002 or length[i]>3.9:continue
        j=i%n
        return np.array([pre[j],c[j],lift[j],end[j]]),R[j],path[0,i],float(offsets[j])
    return None
def smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3-2*x)
def arm_plan(q,s,chosen):
    points,R,ref,yaw=chosen
    plan=np.zeros((500,6))
    plan[:140]=ref
    for start,n,span,j in [(140,60,48,1),(200,108,94,2),(308,24,1,2),(332,124,106,3)]:
        for i in range(n):
            if j!=2 or start!=308:
                p=points[j-1]+smooth((i+1)/span)*(points[j]-points[j-1])
                if i<=span:ref=solve(ref[None],np.array([s]),p[None],R[None],7)[0]
            plan[start+i]=ref
    plan[456:]=ref
    return plan
def make(seed,count):
    rng=np.random.default_rng(seed)
    for i in range(count):
        b=i%2
        x=rng.uniform(.15,.31) if not b else rng.uniform(.08,.19)
        y=rng.uniform(-.04,.095) if not b else rng.uniform(.12,.245)
        angles=home[0]+rng.uniform(-1,1,6)*[.18,.15,.14,.18,.12,.17]
        if b:angles+=[.48,.12,-.38,.21,-.30,.45]
        yaw=rng.uniform(-85,85)
        for s in (0,1):
            k=1-2*s
            direction=np.array([-k,-.48*b,0])
            yield s,angles*k,np.array([x*k,y,.7743]),yaw*k,.1*direction/norm(direction),b
if __name__=='__main__':
    for s,q,_,yaw,d,b in make(47061,2):
        p=np.array([.21*(1-2*s),.06,.77127])
        for g in (0,1):
            chosen=plan(q,p,s,g,yaw,d)
            print(s,g,chosen[-1] if chosen else None, [config(s,g,h) is not None for h in (0,1)])
            if chosen:
                path=arm_plan(q,s,chosen)
                print('jump',np.max(abs(np.diff(path,axis=0))),np.linalg.det(chosen[1]))

