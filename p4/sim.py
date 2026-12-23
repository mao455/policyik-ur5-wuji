"""Independent P4 executor. No calls to the golf27 execution environment."""
import os,sys,time,traceback,json,hashlib
from pathlib import Path
start=time.monotonic()
out=Path(os.environ['P3_OUT']).resolve()
assert out.parent==Path('outputs/p4').resolve() and not out.exists()
out.mkdir()
seed,count=int(sys.argv[1]),int(sys.argv[2])
cells=sys.argv[3].split(',')
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,enable_cameras=True)

def run():
    import numpy as np
    import torch,yaml
    from p3 import scene
    from p3.capture import CameraRig,CameraCollectConfig,_apply_robot_wrist_camera_profile,bench
    from .control import Policy
    from .planner import make
    from .judge import score
    from contextlib import redirect_stdout
    import io
    from .fixture import add_neighbor,place
    add_neighbor(scene)
    lab=scene.Lab(1)
    scene.sim.DomeLightCfg(intensity=1800).func('/World/Light',scene.sim.DomeLightCfg(intensity=1800))
    cfg=yaml.safe_load((bench/'configs/collect/default.yaml').read_text())
    _apply_robot_wrist_camera_profile(cfg,'multi_ur5_wuji_with_flange')
    cams=[CameraCollectConfig.from_dict(c) for c in cfg['camera_list'] if c['id']!='cam_chest']
    rig=CameraRig(lab.sim,cams,True,False,lab.robot)
    lab.sim.reset()
    rig.initialize_after_reset()
    pv=lab.ball._physics_sim_view
    lab.cv=pv.create_rigid_contact_view('/World/envs/env_*/Robot/('+'|'.join(lab.names)+')')
    lab.ballcv=pv.create_rigid_contact_view('/World/envs/env_*/Object3')
    print('COLD',time.monotonic()-start)
    def observe(j,renders=0):
        rgb={}
        if renders:
            rig.sync_mounted_camera_poses()
            for _ in range(renders):lab.sim.render()
            rgb={k:v.rgb.copy() for k,v in rig.capture(.05).items() if v.rgb is not None}
        q=lab.robot.data.joint_pos[0]
        a=torch.cat([q[lab.ids].flatten(),q[lab.hand].flatten()]).cpu().numpy()
        return dict(t=j*.05,q=a,rgb=rgb)
    for idx,(s,q,center,yaw,d,b) in enumerate(make(seed,count)):
        initial=None
        for cell in cells:
            name=f'{idx:03d}_{cell}'
            group=cell[0]
            g=int(group in 'CDE')
            h=int(group in 'BD')
            alt=int(cell[1])
            t0=time.monotonic()
            with redirect_stdout(io.StringIO()):
                place(lab,scene,s,center,b)
                lab.initial(np.array([s]),q[None],center[None])
            t1=time.monotonic()
            if initial is None:
                initial=observe(0,20 if idx==0 else 7)
                np.savez_compressed(out/f'prefix_{idx:03d}.npz',q=initial['q'],**initial['rgb'])
            packet=observe(0)
            assert np.allclose(initial['q'],packet['q'],atol=1e-6,rtol=0)
            packet['rgb']=initial['rgb']
            first=packet['q'].copy()
            t2=time.monotonic()
            policy=Policy(packet,s,g,h,alt,yaw,d,535 if b else 600,group=='E')
            if cell==cells[0] or idx<2:
                polluted=dict(packet,dq=np.inf,seed=-1,layout='irrelevant',force=10,future=42)
                check=Policy(polluted,s,g,h,alt,yaw,d,535 if b else 600,group=='E')
                assert check.cause==policy.cause
                if not check.cause:
                    assert np.array_equal(check.path,policy.path)
                    assert np.array_equal(check.nodes,policy.nodes)
                    assert check.step(dict(polluted,t=np.nan)) is None and check.cause.startswith('invalid_')
            planning=time.monotonic()-t2
            ticks=[]
            observed_prefix=hashlib.sha256()
            for k,img in sorted(packet['rgb'].items()):
                observed_prefix.update(k.encode())
                observed_prefix.update(img.tobytes())
            j=0
            while not policy.cause:
                now=time.monotonic()
                if j:packet=observe(j,3 if policy.camera() else 0)
                action=policy.step(packet)
                ticks.append(time.monotonic()-now)
                if action is None:break
                z,u=action
                lab.tick(lab.tensor(z[None]),lab.tensor(u[None]))
                j+=1
            history=getattr(policy,'history',[])
            assert j==len(history)
            info=dict(case=name,family=idx//2,side=s,transfer=b,cell=cell,group=group,alt=alt,
                q0=first.tolist(),rgb_hash=observed_prefix.hexdigest(),rgb_ms=1000*(t2-t1),planning_ms=1000*planning,
                estimate=None if policy.p is None else policy.p.tolist(),yaw=policy.yaw,
                ticks=j,reason=policy.cause,close=policy.close,i=policy.i,
                elapsed=time.monotonic()-t0)
            meta=[h[2] for h in history]
            np.savez_compressed(out/(name+'.npz'),q=np.array([h[0] for h in history]),
                issued=np.array([h[1] for h in history]),latency=ticks,meta=json.dumps(meta))
            # Terminated trajectories only. No score is passed back into Policy.
            info.update(score(lab,meta,d,policy.cause))
            with (out/'results.jsonl').open('a') as f:f.write(json.dumps(info,default=lambda x:x.item())+'\n')
            print('DONE',name,j,policy.cause,policy.i,round(info['elapsed'],2))
    print('FINISHED',time.monotonic()-start)
try:
    run()
except BaseException:
    traceback.print_exc()
    os._exit(1)
os._exit(0)
