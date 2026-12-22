"""Batched policy interface in right-arm convention. Native poses are [xyz,wxyz]."""
import math,json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from quats import _quat_multiply_wxyz as mul, _quat_conjugate_wxyz as conj, quat_error_rotvec_body as rotvec

SLICES=dict(q=[0,6],dq=[6,12],goal=[12,15],kp=[15,24],p=[24,27],r=[27,30],
            fine_p=[30,33],fine_r=[33,36],history=[36,38],z=[38,44],action=[44,50])

def mat(q):
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),1).view(-1,3,3)
def apply(r,v):
    return (r@v[:,:,None]).squeeze(2)
def local(base,pose):
    inv=conj(base[:,3:])
    return torch.cat((apply(mat(inv),pose[:,:3]-base[:,:3]),mul(inv,pose[:,3:])),1)
def compose(base,pose):
    return torch.cat((base[:,:3]+apply(mat(base[:,3:]),pose[:,:3]),mul(base[:,3:],pose[:,3:])),1)
def error(p,g):
    return torch.stack(((p[:,:3]-g[:,:3]).norm(dim=1),rotvec(p[:,3:],g[:,3:]).norm(dim=1)),1)
def quat(R):
    return np.roll(Rotation.from_matrix(R).as_quat(),1,-1)

class Memory:
    def __init__(self,meta,side):
        self.meta=meta
        self.side=side
        self.left=side[:,None].bool()
        self.sign=(1.-2*side[:,None])
        self.tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=side.device)
        self.home=self.tensor(meta['home'])[0]
        self.bias=self.tensor(meta['bias'])*self.left
        self.limits=self.tensor(meta['limits'])[side]
        self.z=self.home.repeat(len(side),1)
        self.last=torch.zeros_like(self.z)
        self.best=torch.zeros_like(self.z[:,0])
        self.before=self.best.clone()
        self.rho=self.best.clone()
        self.err=torch.zeros_like(self.z[:,:2])
        self.goal=self.tensor([0,0,0,1,0,0,0]).repeat(len(side),1)
        J=np.array(meta['J'])
        self.jq=self.tensor(quat(np.diag([1,-1,1])@J[:3,:3])).expand(len(side),4)
        self.jt=self.tensor(J[:3,3]).expand(len(side),3)
        self.m=self.tensor([1,-1,1])
        self.mq=self.tensor([1,-1,1,-1])
        self.scales=self.tensor([.01,math.radians(20),.0005,math.radians(.25)])
        A=np.array(meta['chain'])
        self.cp=self.tensor(A[:,:,:3,3])[side]
        self.cq=self.tensor(quat(A[:,:,:3,:3].reshape(-1,3,3)).reshape(2,7,4))[side]
    def fk(self,q):
        p=self.cp[:,0]
        r=self.cq[:,0]
        for j,a in enumerate((q*.5).unbind(1)):
            zero=torch.zeros_like(a)
            r=mul(r,torch.stack((a.cos(),zero,zero,a.sin()),1))
            p=p+apply(mat(r),self.cp[:,j+1])
            r=mul(r,self.cq[:,j+1])
        return torch.cat((p,torch.nn.functional.normalize(r)),1)
    def canonical(self,t):
        p=(t[:,:3]+apply(mat(t[:,3:]),self.jt))*self.m
        r=mul(t[:,3:]*self.mq,self.jq)
        return torch.where(self.left,torch.cat((p,r),1),t)
    def record(self,pose,idx=None):
        if idx is None:idx=slice(None)
        e=error(pose,self.goal[idx])
        self.err[idx]=e
        self.rho[idx]=torch.maximum(e[:,0]*1000,e[:,1]/math.radians(.2))
    def reset_rows(self,idx,q,goal,pose):
        self.z[idx]=q
        self.last[idx]=0
        self.goal[idx]=goal
        self.record(pose,idx)
        self.before[idx]=self.best[idx]=self.rho[idx]
    def advance(self,pose):
        self.record(pose)
        self.before.copy_(self.best)
        self.best=torch.minimum(self.best,self.rho)
    def encode(self,q,dq,pose,noise=False):
        t,g=self.canonical(pose),self.canonical(self.goal)
        R=mat(t[:,3:])
        diff=g[:,:3]-t[:,:3]
        kp=diff[:,None,:]+.3*(mat(g[:,3:])-R).transpose(1,2)
        p=apply(R.transpose(1,2),diff)
        r=rotvec(t[:,3:],g[:,3:])
        s=self.scales
        h=torch.stack((self.before,self.rho-self.before),1).div(20).clamp(0,1)
        joint=torch.cat((self.bias+self.sign*q-self.home,self.sign*dq),1)
        if noise:joint+=torch.empty_like(joint).uniform_(-.01,.01)
        obs=torch.cat((joint,g[:,:3],kp.flatten(1),torch.cat((p/s[0],r/s[1],p/s[2],r/s[3]),1).clamp(-1,1),
                       h,self.sign*(self.z-q),self.last),1)
        assert obs.shape==(len(q),50)
        return obs
    def integrate(self,a):
        p,r=self.err.unbind(1)
        gain=.1+.9*torch.maximum((p-.0005)/.00881,(r-math.radians(.415))/math.radians(1.913)).clamp(0,1)
        raw=.0625*gain[:,None]*self.sign*a
        self.sat=raw.abs()>.05
        unbounded=self.z+raw.clamp(-.05,.05)
        self.z=unbounded.clamp(self.limits[:,:,0],self.limits[:,:,1])
        self.hit=unbounded!=self.z
        self.last.copy_(a)
        return self.z

