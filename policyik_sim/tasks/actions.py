"""Accumulated reference for the two native arms."""
import json
from pathlib import Path
import torch
import numpy as np
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from gravity_compensation import GravityCompensator
from core import Memory,local,compose,mat,apply,error,SLICES

class Arm(ActionTerm,Memory):
    def __init__(self,cfg,env):
        ActionTerm.__init__(self,cfg,env)
        n=env.num_envs
        self.rows=torch.arange(n,device=env.device)
        Memory.__init__(self,json.loads(Path('data/robot.json').read_text()),self.rows%2)
        a=self._asset
        ids=[[a.joint_names.index(x) for x in names] for names in self.meta['order']]
        print('right/left indices',ids,SLICES)
        ids=torch.tensor(ids,device=env.device)
        self.ids=ids[self.side]
        self.passive=ids[1-self.side]
        self.fingers=[i for i,name in enumerate(a.joint_names) if 'finger' in name]
        assert len(self.fingers)==40
        def bodies(key):
            return torch.tensor([a.body_names.index(x) for x in self.meta[key]],device=env.device)[self.side]
        self.tcp=bodies('tcp')
        self.base=bodies('base')
        self.hold=a.data.default_joint_pos.clone()
        self.target=self.hold.clone()
        lim=a.data.soft_joint_pos_limits[self.rows[:,None],self.ids]
        assert torch.allclose(lim,self.limits,atol=.001),lim[:2]
        self.limits=lim
        self.meta['limits']=lim[:2].tolist()
        self.ff=GravityCompensator(a)
        self.count=0
        self.fresh=torch.ones(n,dtype=torch.bool,device=env.device)
        self.shaping=torch.zeros_like(self.best)
        self.phi=self.best.clone()
        self.stamp=-1
        self.goal_world=self.goal.clone()
        self.q=self.z.clone()
        self.dq=self.last.clone()
        self.pose=self.goal.clone()
        self.noise=env.cfg.training
        pool=np.load('data/train.npz')
        self.starts=self.tensor(pool['q'])
        self.poses=self.tensor(pool['pose'])
        self.request=None
        self.diag=torch.zeros(n,11,device=env.device)
    @property
    def action_dim(self):return 6
    @property
    def raw_actions(self):return self.last
    @property
    def processed_actions(self):return self.z
    def read(self):
        a=self._asset.data
        self.q=a.joint_pos.gather(1,self.ids)
        self.dq=a.joint_vel.gather(1,self.ids)
        link=a.body_link_pose_w
        self.root=link[self.rows,self.base]
        self.pose=local(self.root,link[self.rows,self.tcp])
    def set_rows(self,idx):
        side=self.side[idx]
        if self.request is None:
            count=len(self.starts)
            k=torch.randint(count,side.shape,device=self.device)
            l=(k+torch.randint(1,count,side.shape,device=self.device))%count
            q,g=self.starts[k,side],self.poses[l,side]
        else:
            q,g=[x[idx] for x in self.request]
        full=self.hold[idx].scatter(1,self.ids[idx],q)
        self.target[idx]=full
        self._asset.write_joint_state_to_sim(full,torch.zeros_like(full),env_ids=idx)
        self._asset.set_joint_position_target(full,env_ids=idx)
        self.q[idx]=q
        self.dq[idx]=0
        pose=self.fk(self.q)[idx]
        self.pose[idx]=pose
        self.reset_rows(idx,q,g,pose)
        self.phi[idx]=-self.rho[idx].clamp(max=50)
        self.shaping[idx]=0
        self.fresh[idx]=True
        self.stamp=self._env.common_step_counter
        self.goal_world[idx]=compose(self._asset.data.body_link_pose_w[self.rows[idx],self.base[idx]],g)
    def measure(self):
        step=self._env.common_step_counter
        if self.stamp==step:return
        self.read()
        self.advance(self.pose)
        new=-self.rho.clamp(max=50)
        self.shaping=.99*new-self.phi
        self.phi=new
        self.fresh.zero_()
        self.stamp=step
    def process_actions(self,actions):
        self.target.scatter_(1,self.ids,self.integrate(actions))
        self.diag[:,0]+=self.sat.float().mean(1)
        self.diag[:,1]+=self.hit.float().mean(1)
    def apply_actions(self):
        self._asset.set_joint_position_target(self.target)
        self.ff.apply()
        self.count+=1
    def monitor(self):
        a=self._asset.data
        delta=(a.joint_pos-self.hold).abs()
        v=a.joint_vel.gather(1,self.ids).abs()
        active=a.joint_pos.gather(1,self.ids)
        over=torch.maximum(self.limits[:,:,0]-active,active-self.limits[:,:,1]).amax(1)
        values=torch.cat((v,delta.gather(1,self.passive).amax(1,True),
                          delta[:,self.fingers].amax(1,True),over[:,None]),1)
        self.diag[:,2:]=torch.maximum(self.diag[:,2:],values)

@configclass
class ArmCfg(ActionTermCfg):
    class_type=Arm
    asset_name: str='robot'

