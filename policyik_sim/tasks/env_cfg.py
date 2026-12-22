import torch
from isaaclab.envs import ManagerBasedRLEnv,ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as lab
from isaaclab.managers import ObservationGroupCfg,ObservationTermCfg as Obs,RewardTermCfg as Reward,TerminationTermCfg as Done,EventTermCfg as Event
from isaaclab.utils import configclass
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from .actions import ArmCfg,mat
from . import mdp
import robot

def arm(env):
    return env.action_manager.get_term("arm")
def reset(env,env_ids):
    arm(env).set_rows(env_ids)
def observe(env):
    t=arm(env)
    return t.encode(t.q,t.dq,t.pose,t.noise)
def pos(env):
    t=arm(env)
    t.measure()
    t.pre_reset_error=t.err.clone()
    return t.err[:,0]
def fine(env):
    return 1-torch.tanh(pos(env)/.1)
def kp(env,std):
    t=arm(env)
    dR=mat(t.goal[:,3:])-mat(t.pose[:,3:])
    d=t.goal[:,:3]-t.pose[:,:3]
    e=d[:,None]+.45*(dR-dR.mean(2,keepdim=True)).transpose(1,2)
    return 1-torch.tanh(e.norm(dim=2).mean(1)/std)
def vel(env):
    return arm(env).dq.square().sum(1)
def term(fn,w):
    return Reward(func=fn,weight=w,params={'command_name':'goal','asset_cfg':None})

@configclass
class Rewards:
    position=Reward(func=pos,weight=-.2)
    position_fine=Reward(func=fine,weight=.1)
    keypoint=Reward(func=kp,weight=1.,params={'std':.20})
    keypoint_sharp=Reward(func=kp,weight=1.,params={'std':.05})
    backslide=term(mdp.backslide_penalty,.2)
    potential=term(mdp.potential_shaping,1.)
    dwell=term(mdp.dwell_reward,1.)
    improvement=term(mdp.improvement_reward,26.831)
    margin=Reward(func=mdp.joint_margin_cost,weight=-1.,params={'asset_cfg':None,'rho_gate':10.})
    action_rate=Reward(func=lab.action_rate_l2,weight=-.0005)
    joint_vel=Reward(func=vel,weight=-.0005)
@configclass
class Policy(ObservationGroupCfg):
    state=Obs(func=observe)
@configclass
class Scene(InteractiveSceneCfg):
    robot=robot.config()
@configclass
class Actions:
    arm=ArmCfg()
@configclass
class Config(ManagerBasedRLEnvCfg):
    scene=Scene(num_envs=128,env_spacing=3.5,replicate_physics=True)
    training:bool=False
    seed=1
    sim=SimulationCfg(dt=1/60,render_interval=3,device="cuda:0")
    decimation=3
    episode_length_s=6.
    actions=Actions()
    observations={'policy':Policy(enable_corruption=False)}
    events={'initial':Event(func=reset,mode='reset')}
    rewards=Rewards()
    terminations={'timeout':Done(func=lab.time_out,time_out=True)}
    commands={}
    curriculum={}

class MixedEnv(ManagerBasedRLEnv):
    def schedule(self):
        for key,weight in [('action_rate',-.025),('joint_vel',-.005)]:
            cfg=self.reward_manager.get_term_cfg(key)
            cfg.weight=weight
            self.reward_manager.set_term_cfg(key,cfg)
        print("motion course at",self.common_step_counter+1)
    def step(self,a):
        if self.common_step_counter==4500:self.schedule()
        return super().step(a)

