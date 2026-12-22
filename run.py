import argparse,time
start=time.monotonic()
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('mode',choices=['check','baseline','train','val','test','infer','probe','verify'])
p.add_argument('--n',type=int,default=128)
p.add_argument('--to',type=int,default=500)
p.add_argument('--resume')
p.add_argument('--side',choices=['right','left'],default='right')
p.add_argument('--goal',nargs=7,type=float)
p.add_argument('--model',default='artifacts/best.pt')
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
args.headless=True
assert args.n%2==0
launcher=AppLauncher(args)
app=launcher.app
import gymnasium as gym, torch, numpy as np,json,os,traceback
from pathlib import Path
from policyik_sim.tasks.env_cfg import Config,arm
from core import error,local,compose,mat,apply
from quats import _quat_conjugate_wxyz as conj,_quat_multiply_wxyz as mul

def report(key,e):
    vals=torch.quantile(e,e.new_tensor([.50,.95,1.]),dim=0)
    print(key,'mm/deg P50 P95 Max',(vals*e.new_tensor([1e3,180/np.pi])).tolist())
    assert e[:,0].max()<.00025 and e[:,1].max()<.0005
def check(env,t):
    qpool=t.starts[:1024].reshape(-1,6)
    expected=t.poses[:1024].reshape(-1,7)
    es=[]
    mirrors=[]
    inverse=[]
    worlds=[]
    for q,p in zip(qpool.split(args.n),expected.split(args.n)):
        t.request=q,p
        obs=env.reset()[0]['policy']
        assert obs[:,38:].abs().max()<1e-6
        t.read()
        es.append(error(t.pose,p))
        pc=t.canonical(t.pose)
        mirrors.append(error(pc[::2],pc[1::2]))
        R=mat(pc[:,3:])
        m=torch.diag(t.m)
        J=t.tensor(t.meta['J'])
        rl=m@R@J[:3,:3].T
        pl=t.m*pc[:,:3]-apply(rl,t.jt)
        delta=rl.transpose(1,2)@mat(t.pose[:,3:])
        phi=torch.atan2((delta-delta.transpose(1,2)).flatten(1).norm(dim=1)/2**1.5,(delta.diagonal(dim1=1,dim2=2).sum(1)-1)/2)
        inverse.append(torch.stack(((pl-t.pose[:,:3]).norm(dim=1),phi),1)[1::2])
        worlds.append(error(local(t.root,t.goal_world),t.goal))
    report('mirror 1024',torch.cat(mirrors))
    report('inverse 1024',torch.cat(inverse))
    report('world 2048',torch.cat(worlds))
    e=torch.cat(es)
    report("USD right",e[::2])
    report("USD left",e[1::2])
    t.request=q,p
    pc=t.canonical(t.pose)
    report("mirror",error(pc[::2],pc[1::2]))
    assert torch.allclose(torch.linalg.det(mat(pc[:,3:])),torch.ones_like(t.rho),atol=2e-5)
    report('world roundtrip',error(local(t.root,t.goal_world),t.goal))
    home=t.hold.gather(1,t.ids)
    pose=t.fk(home)
    t.request=home,pose
    env.reset()
    t.read()
    print('home',t.pose[:2])
    report('home FK',error(pose,t.pose))
    print('bases',local(t.root[0:1]-torch.nn.functional.pad(env.scene.env_origins[:1],(0,4)),t.root[1:2]-torch.nn.functional.pad(env.scene.env_origins[1:2],(0,4))))
    zero=torch.zeros_like(home)
    n=t.count
    for _ in range(107):env.step(zero)
    assert t.count-n==321
    print('zero',t.diag.amax(0),t.err.amax(0),'ff',t._asset.data.joint_effort_target.abs().amax())
    assert t.err[:,0].max()<.001 and t.diag[:,8:10].max()<.005
    for direction in [-1,1]:
        env.reset()
        a=zero.clone()
        rows=t.rows
        j=(rows//2)%6
        a[rows,j]=direction*t.sign[:,0]*.5
        env.step(a)
        for _ in range(4):env.step(zero)
        delta=(t.q-home)[rows,j]*direction
        print('micro',direction,delta[:12])
        assert delta.min()>.001
    prior=[v.clone() for v in (t.z,t.last,t.phi,t.best,t.goal)]
    env._reset_idx(t.rows[::3])
    mask=t.rows%3!=0
    assert all(torch.equal(v[mask],old[mask]) for v,old in zip((t.z,t.last,t.phi,t.best,t.goal),prior))
    g=pose.clone()
    g[:,3:]=mul(pose[:,3:],t.tensor([.5,0,0,.8660254]).expand(len(g),4))
    t.request=home,g
    x=env.reset()[0]['policy']
    assert x[:,27:30].abs().amax(1).min()>.9
    print('SELF CHECK PASS')
def main():
    torch.manual_seed(1)
    cfg=Config()
    cfg.scene.num_envs=args.n
    cfg.training=args.mode in ['train','probe']
    task='PolicyIK-UR5-Wuji-v0' if cfg.training else 'PolicyIK-UR5-Wuji-Eval-v0'
    e=gym.make(task,cfg=cfg).unwrapped
    t=arm(e)
    view=t._asset.root_physx_view
    print('loaded seconds',time.monotonic()-start,task,'N',args.n,'dt',e.step_dt,'episode',e.max_episode_length)
    for key in ['get_dof_stiffnesses','get_dof_dampings','get_dof_max_velocities','get_dof_max_forces','get_solver_position_iteration_counts','get_solver_velocity_iteration_counts','get_enabled_self_collisions']:
        if hasattr(view,key):
            v=getattr(view,key)()
            print(key,v[:2].cpu().gather(1,t.ids[:2].cpu()) if v.ndim==2 and v.shape[1]>=12 else v[:2])
    import omni.usd
    from pxr import Usd,PhysxSchema
    stage=omni.usd.get_context().get_stage()
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Robot')):
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            api=PhysxSchema.PhysxArticulationAPI(prim)
            print("USD solver position, velocity, self-collisions",prim.GetPath(),api.GetSolverPositionIterationCountAttr().Get(),
                  api.GetSolverVelocityIterationCountAttr().Get(),api.GetEnabledSelfCollisionsAttr().Get())
    print(e.reward_manager,'4501 action_rate=-.025 vel=-.005')
    assert e.max_episode_length==120
    original=e.scene.update
    def update(dt):
        original(dt)
        t.monitor()
    e.scene.update=update
    if args.mode=='check':check(e,t)
    else:
        from policyik_sim.train import dispatch
        dispatch(e,t,args)
    e.close()
    print('completed seconds',time.monotonic()-start)
try:
    main()
except BaseException:
    traceback.print_exc()
    os._exit(1)
app.close()

