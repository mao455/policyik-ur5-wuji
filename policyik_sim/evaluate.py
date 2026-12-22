"""One fixed target and 107 post-step samples per task, interleaved R,L."""
import time,torch,numpy as np
from pathlib import Path
from core import error
from .train import export,atomic

@torch.no_grad()
def evaluate(e,t,agent,args):
    if args.mode=='baseline':
        frozen=export(agent,t,0)
        atomic(frozen,'artifacts/actor0.pt')
        names=['zero','val0']
    else:
        frozen=torch.load(args.model,map_location='cpu',weights_only=False)
        names=[('val'+str(frozen['steps']//98304)) if args.mode=='val' else (args.side if args.mode=='infer' else 'test')]
    if args.mode=='verify':
        from controller import Controller,Memory
        names=['independent'+str(frozen['steps']//98304)]
        ctrl=Controller(args.model,'cuda:0')
    agent.model.load_state_dict(frozen['model'],strict=True)
    agent.model.eval()
    if args.mode=='infer':
        assert args.n==2
        goal=t.tensor(args.goal)
        assert torch.isfinite(goal).all() and abs(goal[3:].norm()-1)<.001
        goal[3:]/=goal[3:].norm()
        q=t.hold.gather(1,t.ids)
        g=t.fk(q)
        side=int(args.side=='left')
        g[side]=goal
    else:
        split='test' if args.mode=='test' else 'val'
        source=np.load('data/'+split+'.npz')
        q=t.tensor(source['q']).view(-1,6)
        g=t.tensor(source['pose']).view(-1,7)
    assert len(q)%args.n==0
    for name in names:
        start=time.monotonic()
        rows=[]
        for qb,gb in zip(q.split(args.n),g.split(args.n)):
            t.request=qb,gb
            obs=e.reset()[0]['policy']
            assert obs.shape==(args.n,50) and obs[:,38:].abs().max()<1e-6
            t.diag.zero_()
            seq=[]
            initial=t.pose.clone()
            if args.mode=='verify':
                m=Memory(ctrl.meta,t.side)
                m.reset_rows(slice(None),qb,gb,m.fk(qb))
                delta=[]
            for k in range(107):
                if args.mode=='verify':
                    fk=m.fk(t.q)
                    if k:m.advance(fk)
                    a=ctrl.act(m.encode(t.q,t.dq,fk))
                    expected=m.integrate(a)
                    ref=agent.model({'is_train':False,'prev_actions':None,'obs':obs.clamp(-100,100),'rnn_states':None})['mus']
                    delta.append((ctrl.act(obs)-ref).abs().max())
                    t.err.copy_(m.err)
                elif name=='zero':a=torch.zeros_like(qb)
                else:
                    a=agent.model({'is_train':False,'prev_actions':None,'obs':obs.clamp(-100,100),'rnn_states':None})['mus']
                o,r,done,trunc,_=e.step(a)
                if args.mode=='verify':
                    assert torch.allclose(expected,t.z,atol=1e-6)
                assert not (done|trunc).any()
                obs=o['policy']
                seq.append(torch.cat((t.q,t.dq,t.pose,t.err,t.z,a),1))
            if args.mode=='verify':print('same obs maximum action difference',torch.stack(delta).max())
            rows.append((torch.stack(seq,1),initial,t.diag.clone()))
        data,initial,diag=[torch.cat(chunk).cpu().numpy() for chunk in zip(*rows)]
        np.savez('artifacts/'+name+'.npz',traj=data,q0=q.cpu().numpy(),goal=g.cpu().numpy(),initial=initial,diag=diag)
        tail=data[:,-20:,19:21]*[1000,180/np.pi]
        print(name,'seconds',time.monotonic()-start,'median',np.median(tail.mean(1),0),
              'R L mean',((tail.mean(1)<=[10,2]).all(1)).reshape(-1,2).sum(0),
              'hold',((tail<=[10,2]).all((1,2))).reshape(-1,2).sum(0),'diag',diag.max(0))
        if args.mode=='infer':
            print(args.side,'input',args.goal,'actual',data[side,-1,12:19],'error mm deg',tail[side,-1])

