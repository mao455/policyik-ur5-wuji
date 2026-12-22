import os, subprocess, hashlib, json, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import cdist

root=Path(os.getenv('IK_ASSET','../bench/data/dex2bench_dataset/Robots_p/ur5+wuji')).resolve()
urdf=root/'urdf/Multi_UR5_wuji_with_flange.urdf'
usd=root/'usd/Multi_UR5_wuji_with_flange.usd'
names=[j+'_joint' for j in ['shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3']]
base=['base_link','L_arm_base_link']
tcp=['right_palm_link','left_palm_link']
orders=[names,['L_arm_'+j for j in names]]
home=np.array([1.57,-1.57,1.57,0,1.57,0])
b=(np.pi-3.14)*np.array([1,0,0,1,0,0])
M=np.diag([1,-1,1,1])
X=np.diag([-1,1,1,1])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def vec(a):
    return np.fromstring(a,sep=' ')
def chain(side):
    js={j.find('child').get('link'):j for j in ET.parse(urdf).findall('joint')}
    link=tcp[side]
    path=[]
    while link!=base[side]:
        j=js[link]
        path.insert(0,j)
        link=j.find('parent').get('link')
    mats=[]
    limits=[]
    T=np.eye(4)
    for j in path:
        origin=j.find('origin')
        A=np.eye(4)
        A[:3,3]=vec(origin.get('xyz'))
        A[:3,:3]=R.from_euler('xyz',vec(origin.get('rpy'))).as_matrix()
        T=T@A
        if j.get('type')!='fixed':
            assert j.get('name')==orders[side][len(mats)]
            assert np.allclose(vec(j.find('axis').get('xyz')),[0,0,1])
            limits.append([float(j.find('limit').get(f)) for f in ('lower','upper')])
            mats.append(T)
            T=np.eye(4)
    assert len(mats)==6
    return np.array(mats+[T]),np.array(limits)

def fk(ch,q):
    T=np.broadcast_to(np.eye(4),(len(q),4,4))
    pts=[]
    for A,theta in zip(ch,q.T):
        Z=np.broadcast_to(np.eye(4),T.shape).copy()
        Z[:,0,0]=Z[:,1,1]=np.cos(theta)
        Z[:,1,0]=np.sin(theta)
        Z[:,0,1]=-Z[:,1,0]
        T=T@A@Z
        pts.append(T[:,:3,3])
    return T@ch[6],np.stack(pts,1)

def pose(T):
    return np.c_[T[:,:3,3],np.roll(R.from_matrix(T[:,:3,:3]).as_quat(),1,1)]

def envelope(T,pts):
    # Narrow spheres along non-adjacent arm segments, wrist and hand
    line=lambda a,d: a[:,None]+np.linspace(0,1,6)[None,:,None]*(d-a)[:,None]
    hand=T[:,:3,3]
    return np.concatenate((line(pts[:,1],pts[:,2]),line(pts[:,2],pts[:,3]),
                           pts[:,4:],hand[:,None],(hand+.08*T[:,:3,2])[:,None]),1)
def valid(a,other):
    sep=lambda x,y: (np.square(x[:,:,None]-y[:,None,:]).sum(-1)>.115**2).all((1,2))
    return (a[:,6:,2]>.04).all(1)&(a[:,-2,2]>.08)&sep(a[:,:6],a[:,10:])&sep(a[:,6:10],a[:,14:])&sep(a,other)

def summary(q0,goal,start):
    rel=R.from_quat(np.roll(goal[:,3:],-1,1))*R.from_quat(np.roll(start[:,3:],-1,1)).inv()
    p=lambda a:np.percentile(a,[0,5,50,90,95,100],axis=0).round(5).tolist()
    return dict(q=p(q0),distance_m=p(np.linalg.norm(goal[:,:3]-start[:,:3],axis=1)),rotation_deg=p(np.rad2deg(rel.magnitude())))
def main():
    tic=time.monotonic()
    ch,lim=map(np.array,zip(*[chain(i) for i in range(2)]))
    J=np.linalg.inv(ch[1,6])@X@ch[0,6]
    meta=dict(chain=ch.tolist(),limits=lim.tolist(),bias=b.tolist(),J=J.tolist(),order=orders,tcp=tcp,base=base,
              home=[home.tolist(),(-home).tolist()],hz=20,physics=60,quat='wxyz',seed=1)
    Path('data/robot.json').write_text(json.dumps(meta,indent=2))
    assert usd.exists()
    Path('data/assets.sha256').write_text(''.join(sha(p)+'  '+str(p)+'\n' for p in sorted(root.rglob('*')) if p.is_file()))
    rng=np.random.default_rng(1)
    w=np.array([1.5,1.1,1.2,1.6,1.45,2])
    low=np.maximum(home-w,np.maximum(lim[0,:,0],b-lim[1,:,1])+.02)
    high=np.minimum(home+w,np.minimum(lim[0,:,1],b-lim[1,:,0])-.02)
    other=[envelope(*fk(c,home[None]*(1-2*i))) for i,c in enumerate(ch)]
    chunks=[]
    while sum(map(len,chunks))<100000:
        q=rng.uniform(low,high,(8192,6))
        valid_mask=np.ones(len(q),bool)
        for i,t in enumerate([q,b-q]):
            assert ((t>=lim[i,:,0])&(t<=lim[i,:,1])).all()
            valid_mask &=valid(envelope(*fk(ch[i],t)),other[1-i]+[0,1-2*i,0])
        chunks.append(q[valid_mask])
        assert len(chunks)<500
    q=rng.permutation(np.concatenate(chunks))[:100000]
    tr,va,te=np.split(np.arange(len(q)),[97440,97952])
    Q=np.stack((q,b-q),1)
    T=[fk(ch[i],Q[:,i])[0] for i in range(2)]
    Tc=M@T[1]@J
    assert np.allclose(np.linalg.det(Tc[:,:3,:3]),1)
    delta=T[0]-Tc
    print('FK max matrix diff',abs(delta).max())
    assert abs(delta).max()<1e-6
    P=np.stack([pose(t) for t in T],1).astype('f')
    Q=Q.astype('f')
    for i in range(2):
        assert len(np.unique(P[:,i].round(6),axis=0))==len(q)
    np.savez('data/split.npz',canonical=q,train=tr,val=va,test=te)
    stats={}
    for s,ids in zip(('train','val','test'),(tr,va,te)):
        a,g=(ids,np.roll(ids,1)) if s=='train' else np.split(ids,2)
        np.savez(f'data/{s}.npz',q=Q[a],pose=P[a if s=='train' else g])
        stats[s]=[summary(Q[a,i],P[g,i],P[a,i]) for i in range(2)]
    Path('data/stats.json').write_text(json.dumps(stats,indent=2))
    Path('data/manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(Path('data').glob('*.npz'))},indent=2))
    print('train distance, rotation',stats['train'][0],time.monotonic()-tic)
if __name__=='__main__':main()
