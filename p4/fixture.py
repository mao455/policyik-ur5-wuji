"""Setup only. Nearby tennis ball is an independent free rigid body."""
import numpy as np
def add_neighbor(scene):
    original=scene.InteractiveScene
    def create(cfg):
        obj=scene.obj[2]
        cfg.neighbor=scene.RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Neighbor",
            spawn=scene.sim.UsdFileCfg(usd_path=obj["path"],scale=tuple(obj["scale"])),
            init_state=scene.RigidObjectCfg.InitialStateCfg(pos=(.30,.20,.82),rot=(1.,0.,0.,0.)))
        return original(cfg)
    scene.InteractiveScene=create
def place(lab,scene,s,center,transfer):
    item=lab.scene['neighbor']
    a=item.data.default_root_state.clone()
    origin=np.array(scene.obj[2]['origin'])
    other=center+np.array([.094*(1-2*s),-.085,.013]) if transfer else np.array([.33,.28,-2.])
    a[:,:3]=lab.tensor(other-origin)
    a[:,3:7]=lab.tensor([1.,0.,0.,0.])
    a[:,7:]=0
    item.write_root_state_to_sim(a)

