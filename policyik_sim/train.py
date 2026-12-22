"""PolicyIK/Isaac Lab rl_games integration. See the first git revision for upstream."""
import json,os,time,copy,random,yaml,math,subprocess
from pathlib import Path
import torch,numpy as np
from rl_games.common import env_configurations,vecenv
from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper,RlGamesGpuEnv
from core import SLICES

P=Path('artifacts')
def atomic(obj,path):
    tmp=str(path)+'.tmp'
    torch.save(obj,tmp)
    os.replace(tmp,path)
def export(agent,t,steps):
    return dict(steps=steps,meta=t.meta,slices=SLICES,model={k:v.detach().cpu() for k,v in agent.model.state_dict().items()})
def log(data):
    print("UPDATE",json.dumps(data,allow_nan=False))
    with open("logs/train.jsonl","a") as f:f.write(json.dumps(data)+'\n')
def mix(agent,t):
    ds=agent.dataset
    orig=ds.update_values_dict
    # rl_games swap_and_flatten01 yields [actor, time]. Reorder ALL fields including mu/sigma.
    tags=t.side.repeat_interleave(24)
    by_side=[torch.where(tags==i)[0] for i in (0,1)]
    def permute(values):
        if values is not None:
            idx=torch.stack([a[torch.randperm(len(a),device=tags.device)] for a in by_side],1).flatten()
            counts=tags[idx].view(4,-1).sum(1)
            if not torch.all(counts==ds.minibatch_size//2):raise ValueError(counts)
            agent.counts=counts
            def take(v):
                if isinstance(v,dict):return {k:take(x) for k,x in v.items()}
                return v[idx] if torch.is_tensor(v) else v
            values=take(values)
        orig(values)
    ds.update_values_dict=permute

def dispatch(e,t,args):
    n=args.n
    cfg=yaml.safe_load(Path('policyik_sim/tasks/agents/rl_games_ppo_cfg.yaml').read_text())
    par=cfg['params']
    par['seed']=1
    c=par['config']
    epochs=args.to*4096//n
    assert args.to<=3500 and epochs*n==args.to*4096
    c.update(num_actors=n,minibatch_size=n*6,max_epochs=epochs,name='wuji',save_frequency=0,
             save_best_after=epochs+1,train_dir='logs/rl_games',print_stats=False)
    if args.mode=='train':Path(f'logs/cfg{args.to}.yaml').write_text(yaml.safe_dump(cfg))
    env=RlGamesVecEnvWrapper(e,'cuda:0',100.,100.)
    vecenv.register('IsaacRlgWrapper',lambda config_name,num_actors,**kwargs:RlGamesGpuEnv(config_name,num_actors,**kwargs))
    env_configurations.register('rlgpu',{'vecenv_type':'IsaacRlgWrapper','env_creator':lambda **kw:env})
    runner=Runner(IsaacAlgoObserver())
    runner.load(cfg)
    runner.reset()
    agent=runner.algo_factory.create(runner.algo_name,base_name='run',params=runner.params)
    if args.mode not in ('train','probe'):
        from .evaluate import evaluate
        return evaluate(e,t,agent,args)
    if args.mode=='probe':
        e.reset()
        for _ in range(15):e.step(torch.randn_like(t.z))
        print("probe free",torch.cuda.mem_get_info())
        return
    mix(agent,t)
    if args.resume:
        state=torch.load(args.resume,map_location='cuda:0',weights_only=False)
        agent.set_full_state_weights(state)
        agent.last_lr=state['lr']
        e.common_step_counter=state['control_steps']
        if e.common_step_counter>4500:e.schedule()
        torch.set_rng_state(state['rng'].cpu())
        torch.cuda.set_rng_state(state['cuda'].cpu())
        assert state['n']==n and state['frame']==agent.epoch_num*n*24
        print('RESTORE',agent.epoch_num,agent.frame,agent.last_lr,e.common_step_counter)
    assert agent.epoch_num<epochs
    orig=agent.train_epoch
    previous=agent.model.a2c_network.mu.weight.detach().clone()
    torch.cuda.synchronize()
    start=time.monotonic()
    timer=None
    def monitored():
        nonlocal timer
        i=agent.epoch_num
        if i==201:
            torch.cuda.synchronize()
            timer=time.monotonic()
        t.diag.zero_()
        values=orig()
        if i==300 and timer is not None:
            torch.cuda.synchronize()
            sec=time.monotonic()-timer
            speed=n*24*100/sec
            rate=dict(n=n,first=201,last=300,seconds=sec,sps=speed,physics_sps=speed*3,
                      epoch_sec=sec/100,estimate_seconds={j:98304*j/speed for j in [500,1500,3500,13000]})
            print('BENCHMARK',rate)
            Path('logs/benchmark.json').write_text(json.dumps(rate,indent=2))
        steps=i*n*24
        assert agent.curr_frames==n*24
        if i==1 or i%10==0 or i==epochs:
            w=agent.model.a2c_network.mu.weight.detach()
            change=(previous-w).abs().max().item()
            assert change>0 and torch.isfinite(t.diag).all() and torch.isfinite(w).all()
            previous.copy_(w)
            metrics=dict(epoch=i,steps=steps,seconds=time.monotonic()-start,left=steps//2,
                         left_per_batch=agent.counts.tolist(),right_per_batch=(n*6-agent.counts).tolist(),
                         weight_delta=change,lr=float(agent.last_lr),control=e.common_step_counter,
                         clip=float(t.diag[:,0].mean()/24),limit_clip=float(t.diag[:,1].mean()/24),
                         max=t.diag[:,2:].amax(0).tolist(),err=t.pre_reset_error.mean(0).tolist(),err_phase="pre_reset",
                         ret=float(agent.game_rewards.get_mean()[0]) if agent.game_rewards.current_size else None,
                         peak_torch=int(torch.cuda.max_memory_reserved()/2**20))
            log(metrics)
        if steps%(98304*100)==0 or i==epochs:
            key=steps//98304
            state=agent.get_full_state_weights()
            state.update(frame=steps,control_steps=e.common_step_counter,lr=agent.last_lr,n=n,
                         rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
            atomic(state,P/f'ckpt{key}.pth')
            atomic(export(agent,t,steps),P/f'actor{key}.pt')
        return values
    agent.train_epoch=monitored
    agent.train()
    torch.cuda.synchronize()
    print('TRAINING SECONDS',time.monotonic()-start)

