"""P4 policy uses only robot kinematics, measured positions, RGB and requests."""
import numpy as np
from scipy.spatial.distance import cdist
from .planner import (config,plan,arm_plan,estimate,limits,bounds,balls,fk,home,
                      smooth,norm,view,vision)
from .gate import Gate,whitelist,rate
from .geometry import finger
from functools import lru_cache

# P1 nonadjacent and opposite arm envelopes including shaft subdivisions.
@lru_cache(None)
def envelope(s):
    base=balls[s]
    extra=[]
    for a,b in ((3,4),(7,8)):
        for x in (.2,.4,.6,.8):
            f=base[a]*(1-x)+base[b]*x
            f[4]=.059 if a==3 else .049
            extra.append(f)
    u=np.vstack([base,extra])
    g=u[:,0].astype(int)
    return g,u[:,1:4],u[:,4],(g>=3)|((g==2)&(u[:,1]<-.15)),np.where(g[:,None]-g[None,:]>=4)

def cloud(q,s):
    groups,p,r,mask,ab=envelope(s)
    poses=fk(q[None],np.array([s]))[0]
    f=poses[groups]
    return (f[:,:3,:3]@p[...,None]).squeeze(-1)+f[:,:3,3],poses[7]

def boxerror(q,b):
    return max((q-b[:,1]).max(),(b[:,0]-q).max())

def valid(o,prev,s,z,h,stage):
    v=abs(rate(o,prev))
    a=o.q[:12].reshape(2,6)
    hand=o.q[12:].reshape(2,20)
    if np.max(v[:12])>1.16:return 'arm_speed'
    if np.max(v[12:])>4.5:return 'digit_speed'
    if np.max(abs(a[1-s]-home[1-s]))>.005:return 'passive_arm'
    if np.max(abs(hand[1-s]-np.r_[.10,np.zeros(19)]))>.005:return 'passive_fingers'
    if abs(hand[s,12:]).max()>.06:return 'idle'
    for j in [0,1]:
        if max(boxerror(a[j],limits[j]),boxerror(hand[j],bounds(j)))>1.e-4:return 'measured_limit'
    if np.max(abs(a[s]-z))>.105:return 'arm_lag'
    if np.max(abs(hand[s]-h))>(.06 if stage<100 else .135):return 'digit_lag'
    if stage>=200 and np.max(abs(hand[s]-h))>.085:return 'overload_proxy'

@lru_cache(128)
def palm_vertices(s,tupleh):
    return np.vstack([np.vstack(finger(s,i,np.array(tupleh)[i*4-4:i*4])) for i in (1,2,3)])*.001

def safe(q,h,s,other,p,stage,neighbor):
    x,T=cloud(q,s)
    g,_,r,mask,(i,j)=envelope(s)
    y,_=cloud(other,1-s)
    rr=envelope(1-s)[2]
    d=[(x[mask,2]-r[mask]-.75).min(),
       (norm(x[i]-x[j])-r[i]-r[j]).min(),
       (cdist(x,y)-r[:,None]-rr).min()]
    # During final approach, only fingers 1-3 may engage the golf ball.
    free=np.ones(len(g),bool)
    if stage>=140:free[20:50]=False
    d.append((norm(x[free]-p)-r[free]-.02127).min())
    V=palm_vertices(s,tuple(h))
    d.append((V@T[2,:3]).min()+T[2,3]-.75)
    if neighbor is not None:
        d.append((norm(x-neighbor)-r-.035).min())
        d.append(norm(V@T[:3,:3].T+T[:3,3]-neighbor).min()-.035)
    keys=['table','self','other','golf','tips','neighbor','neighbor_tips']
    k=int(np.argmin(d))
    return keys[k] if d[k]<.005 else '',float(d[k])

def visual(rgb,q,p):
    # No table prior for a moving ball. Require white interior and outer edges.
    import cv2
    good=[]
    evidence=[]
    for key,img in rgb.items():
        camera=vision.camera(key,q)
        o,R,f,dist=camera
        d=(p-o)@R
        if d[2]<=.02127:continue
        uv=vision.project(p,camera)
        if not(12<uv[0]<628 and 12<uv[1]<468):continue
        if dist is not None and norm(uv-[320,240])>190:continue
        r=f*.02127/d[2]
        if r<4:continue
        a,b=np.maximum(0,(uv-1.7*r).astype(int))
        c,e=np.minimum([640,480],(uv+1.7*r).astype(int))
        bw=vision.mask(img[b:e,a:c],3)
        pix=np.argwhere(bw>0)[:,::-1]+[a+.5,b+.5]
        if len(pix)<.14*np.pi*r*r:continue
        if np.sum(norm(pix-uv)<.84*r)<.13*np.pi*r*r:continue
        edge=np.argwhere(cv2.Canny(bw,50,150)>0)[:,::-1]+[a+.5,b+.5]
        if len(edge)<8:continue
        rays=vision.rays(edge,camera)
        select=abs(norm(np.cross(rays,p-o))-.02127)<.004
        sectors=np.unique(np.floor(np.arctan2(*(edge[select]-uv).T)*8/np.pi)).size
        if sectors>=5 and select.sum()>=8:
            good.append(key)
            evidence.append((o,rays[select]))
    if len(good)<2:return [],None
    from scipy.optimize import least_squares
    def residual(pos):
        return np.concatenate([(norm(np.cross(rr,pos-o))-.02127)*1000 for o,rr in evidence])
    result=least_squares(residual,p,loss='soft_l1',f_scale=1.5,max_nfev=12)
    if norm(result.x-p)>.009 or np.median(abs(result.fun))>2.6:return [],None
    return good,result.x

class Policy:
    def __init__(self,packet,s,g,h,alt,yaw,d,left,curve_only=False):
        self.s=s
        self.g=g
        self.h=h
        self.alt=alt
        self.left=left
        self.cause=''
        self.prev=None
        self.i=0
        self.node=0
        self.close=0
        self.gate=Gate()
        self.lastseen=-100
        self.live=[]
        self.response=0
        self.yaw=None
        self.p=estimate(packet,s)
        if self.p is None:self.cause='vision';return
        o=whitelist(packet)
        self.q0=q=o.q[:12].reshape(2,6)[s]
        # Use the same observation path for a possible green neighbor.
        im=o.rgb['cam_overhead']
        self.neighbor=None
        if (vision.mask(im,2)>0).sum()>60:
            a,_=vision.single(im,2,s)
            if a is not None:self.neighbor,_=vision.fit(o.rgb,o.q[:12].reshape(2,6),2,a)
            if self.neighbor is None:self.cause='neighbor_unknown';return
        chosen=plan(q,self.p,s,g,yaw,d)
        if chosen is None:self.cause='ik';return
        self.yaw=chosen[-1]
        spec=config(s,g,h)
        if spec is None:self.cause='unsafe_preform';return
        self.neutral,self.op,self.end,self.nodes=spec
        if curve_only:
            self.nodes=self.op+smooth(np.arange(1,21)/20)[:,None]*(self.end-self.op)
        self.cont=len(self.nodes)>4
        self.path=arm_plan(q,s,chosen)
        self.z=q.copy()
        self.u=self.neutral.copy()
        self.k=view(s,g)[0]/1000.
        self.history=[]
    def camera(self):
        return self.i>=225 and (self.i in (225,250,307,331,332,456) or self.i-self.lastseen>=5)
    def step(self,packet):
        try:
            return self.inner(whitelist(packet))
        except (ValueError,KeyError,IndexError,TypeError,FloatingPointError) as e:
            self.cause='invalid_'+type(e).__name__
    def inner(self,o):
        i=self.i
        s=self.s
        j=len(self.history)
        if j>=self.left:self.cause='timeout';return
        if j+max(0,472-i)>self.left:self.cause='insufficient_remaining';return
        q=o.q[:12].reshape(2,6)[s]
        other=o.q[:12].reshape(2,6)[1-s]
        a=o.q[12:].reshape(2,20)[s]
        why=valid(o,self.prev,s,self.z,self.u,i)
        if why:self.cause=why;return
        arm=self.path[i]
        if i==99 and abs(arm-q).max()>.01:self.cause='pre_timeout';return
        if i==139 and abs(a-self.op).max()>=.025:self.cause='preform_tracking';return
        if i==199 and abs(arm-q).max()>.002:self.cause='enter_timeout';return
        closing=i==199
        stage='close' if closing else 'pre' if i<100 else 'shape' if i<140 else 'enter' if i<199 else 'lift' if i<308 else 'hold' if i<332 else 'carry' if i<456 else 'end'
        meta=dict(t=j,i=i,stage=stage,node=self.node)
        advance=True
        target=self.neutral if i<100 else self.neutral+(self.op-self.neutral)*smooth((i-99)/34) if i<140 else self.op if i<199 else self.end
        if closing:
            if not self.close:self.start=a.copy()
            self.close+=1
            target=self.nodes[self.node]
        z=self.z+np.clip(arm-self.z,-.044,.044)
        z=np.clip(z,q-.049,q+.049)
        u=self.u+np.clip(target-self.u,-.073,.073)
        if max(boxerror(z,limits[s]),boxerror(u,bounds(s)))>0 or not np.isfinite(np.r_[z,u]).all():self.cause='cmd_limit';return
        if closing:
            final=self.node==len(self.nodes)-1
            # For continuous motion the shadow compares to the final template.
            n=self.node
            ref=self.end if self.cont else target
            checks=self.gate.check(n,a,self.prev.q[12:].reshape(2,20)[s],u,ref,self.start,self.end,abs(q-arm).max()<.025)
            meta.update(**checks,final=final,ref=ref.tolist(),err_cmd=float(np.max(abs(self.u-a))))
            if final:
                arrived=bool(np.max(abs(self.u-self.end))<=.0001)
                if not arrived or not checks['base'] or checks['stable']<4:
                    checks['alternative']=checks['original']
                meta.update(previous_endpoint=arrived,alternative=checks['alternative'])
                advance=checks['alternative' if self.alt else 'original']
            else:
                advance=False
                if self.cont or (checks['count']>=3 and abs(u-target).max()<1e-6 and abs(q-arm).max()<.025):
                    self.node+=1
            if self.close>100:self.cause='closure_timeout';return
            if np.max(abs(u-a))>.085:self.cause='blocked_closing';return
        T=fk(q[None],np.array([s]))[0,7]
        expected=T[:3,3]+T[:3,:3]@self.k
        if i>=200:
            residual=norm((a-self.u)[:12].reshape(3,4))
            self.response=self.response+1 if residual[0]>.003 and residual[1:].max()>.003 else 0
            meta['opposed_frames']=self.response
            if i>=221 and self.response<3:self.cause='no_opposed_response';return
        if self.camera():
            if len(o.rgb)!=5 or any(im.shape!=(480,640,3) or im.dtype!=np.uint8 or im.std()<1 for im in o.rgb.values()):
                self.cause='invalid_camera';return
            views,observed=visual(o.rgb,o.q[:12].reshape(2,6),expected)
            meta['seen']=views
            if len(views)>=2:
                self.lastseen=i
                self.live.append((i,observed.copy()))
                meta['rgb_center']=observed.tolist()
                meta['relative_mm']=((observed-T[:3,3])@T[:3,:3]*1e3).tolist()
            if i>=250 and (i-self.lastseen>5 or len(self.live)<2 or self.live[-1][1][2]<self.p[2]+.025):
                self.cause='no_comotion';return
            if i>=331 and (len(views)<2 or observed[2]<self.p[2]+.05 or
                           np.ptp([v[1][2] for v in self.live])<.035):
                self.cause='lost_before_transport';return
        center=expected if i>=200 else self.p
        for x,f,when in ((q,a,'meas'),(z,u,'cmd')):
            reason,gap=safe(x,f,s,other,center,i,self.neighbor)
            meta[when]=gap
            if reason:self.cause=when+'_'+reason;return
        self.z,self.u=z,u
        self.prev=o
        self.history.append((o.q,np.r_[z,u],meta))
        if advance:self.i+=1
        if self.i==472:self.cause='complete'
        return z,u

