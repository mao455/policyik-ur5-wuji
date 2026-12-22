"""Deployment. The only runtime inputs are side, measured q/dq, and an xyz+wxyz goal."""
from pathlib import Path
import torch
import torch.nn.functional as F
from core import Memory,SLICES

class Controller:
    def __init__(self,path="artifacts/best.pt",device="cpu"):
        self.weights=torch.load(path,map_location=device,weights_only=False)
        self.meta=self.weights['meta']
        self.device=device
        self.mem={}
        assert self.weights['slices']==SLICES
    def reset(self,side,q0,goal):
        assert side in ('right','left')
        m=Memory(self.meta,torch.tensor([int(side=='left')],device=self.device))
        q=m.tensor(q0).view(1,6)
        g=m.tensor(goal).view(1,7).clone()
        assert abs(g[:,3:].norm()-1)<.001 and torch.isfinite(g).all()
        assert ((q>=m.limits[:,:,0])&(q<=m.limits[:,:,1])).all()
        g[:,3:]=F.normalize(g[:,3:])
        m.reset_rows(slice(None),q,g,m.fk(q))
        self.mem[side]=m
    def act(self,obs):
        w=self.weights['model']
        x=((obs.clamp(-100,100)-w['running_mean_std.running_mean'].float())/
           (w['running_mean_std.running_var'].float()+1e-5).sqrt()).clamp(-5,5)
        def fc(x,layer):
            root='a2c_network.'+layer
            return F.linear(x,w[root+'.weight'],w[root+'.bias'])
        for name in ['actor_mlp.0','actor_mlp.2']:
            x=F.elu(fc(x,name))
        return fc(x,'mu').clamp(-100,100)
    @torch.no_grad()
    def step(self,side,q,dq,goal):
        m=self.mem[side]
        q=m.tensor(q).view(1,6)
        dq=m.tensor(dq).view(1,6)
        g=m.tensor(goal).view(1,7)
        if not torch.allclose(m.goal,g,atol=1e-5):raise ValueError('New target requires reset')
        pose=m.fk(q)
        m.advance(pose)
        a=self.act(m.encode(q,dq,pose))
        return m.integrate(a)[0].clone()

def verify(model,trajectory):
    import numpy as np
    c=Controller(model)
    r=np.load(trajectory)
    y=torch.from_numpy(r['traj'])
    side=torch.arange(len(y))%2
    m=Memory(c.meta,side)
    q=torch.from_numpy(r['q0'])
    m.reset_rows(slice(None),q,torch.from_numpy(r['goal']),torch.from_numpy(r['initial']))
    dq=torch.zeros_like(q)
    pose=torch.from_numpy(r['initial'])
    diffs=[]
    fkdiff=[]
    for k in range(y.shape[1]):
        obs=m.encode(q,dq,pose)
        a=c.act(obs)
        fkpose=m.fk(q)
        clone=Memory(c.meta,side)
        clone.goal=m.goal
        clone.z=m.z.clone()
        clone.best=m.before.clone()
        clone.advance(fkpose)
        clone.last=m.last.clone()
        fkact=c.act(clone.encode(q,dq,fkpose))
        fkdiff.append((clone.integrate(fkact)-y[:,k,21:27]).abs().amax(1))
        z=m.integrate(a)
        diffs.append(torch.stack([(a-y[:,k,27:33]).abs().max(),(z-y[:,k,21:27]).abs().max()]))
        m.z.copy_(y[:,k,21:27])
        m.last.copy_(y[:,k,27:33])
        q,dq,pose=y[:,k,:6],y[:,k,6:12],y[:,k,12:19]
        m.advance(pose)
    peak=torch.stack(diffs).amax(0)
    print('same previous state, FK p50 p95 max',torch.quantile(torch.cat(fkdiff),torch.tensor([.5,.95,1.])))
    print('logged poses, max |action,command|',peak)
    assert peak[1]<1e-4
    for i,s in enumerate(['right','left']):c.reset(s,r['q0'][i],r['goal'][i])
    values=[]
    for k in range(107):
        for i,s in enumerate(['right','left']):
            q,dq=(r['q0'][i],np.zeros(6)) if k==0 else (y[i,k-1,:6],y[i,k-1,6:12])
            values.append((c.step(s,q,dq,r['goal'][i])-y[i,k,21:27]).abs().max().item())
    print('open-loop replay of a different controller, P50 P95 max rad',np.percentile(values,[50,95,100]))
if __name__=='__main__':
    import sys
    verify(*sys.argv[1:])

