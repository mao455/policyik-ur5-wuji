"""Task 27 mini-scene. No task runtime or formal sessions. Fixed fixtures for contact-free probes."""

from .geometry import *
import sys

sys.path.insert(0, str(Path("../bench/data/Bench2Dex").resolve()))
import isaaclab.sim as sim
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.utils import configclass
from robots.hand_friction import set_dexterous_hand_friction
from build.table_geometry import resolve_table_geometry, resolve_robot_support_table_geometry
from gravity_compensation import GravityCompensator
import robot
import omni.usd
from pxr import UsdPhysics, UsdShade
from core import compose, mat, apply
import yaml


def robot_spawn(path, cfg, **kw):
    prim = sim.spawn_from_usd(path, cfg, **kw)
    set_dexterous_hand_friction("/World/envs/env_0/Robot", hand_link_keywords=("finger", "palm"))
    return prim


def build(n):
    simctx = sim.SimulationContext(sim.SimulationCfg(dt=1 / 60, render_interval=3, device="cuda:0"))
    cfg = InteractiveSceneCfg(num_envs=n, env_spacing=3.6, replicate_physics=True)
    cfg.robot = robot.config()
    cfg.robot.init_state.pos = tuple(anchors[0])
    cfg.robot.spawn.func = robot_spawn
    table = yaml.safe_load(Path("../bench/data/Bench2Dex/scenes/27_ball_box_loading.yaml").read_text())[
        "table"
    ]
    geo = resolve_table_geometry(tuple(table["size"]), table_z=table["height"])
    support = resolve_robot_support_table_geometry()
    for key, size, c in [
        ("Table", geo.spawn_size, geo.center),
        ("Support", support.size, support.center),
    ]:
        setattr(
            cfg,
            key,
            AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + key,
                spawn=sim.MeshCuboidCfg(size=size, collision_props=sim.CollisionPropertiesCfg()),
                init_state=AssetBaseCfg.InitialStateCfg(pos=c),
            ),
        )
    for j, a in enumerate(obj):
        spawn = sim.UsdFileCfg(
            usd_path=a["path"],
            scale=tuple(a["scale"]),
            rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        )
        spec = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object" + str(j),
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(-1 + j * 0.45, 0.43, 0.85), rot=tuple(a["rotation"])
            ),
        )
        setattr(cfg, "item" + str(j), spec)
    scene = InteractiveScene(cfg)
    simctx.reset()
    stage = omni.usd.get_context().get_stage()
    for i in [0, n - 1]:
        root = "/World/envs/env_" + str(i) + "/Robot"
        material = stage.GetPrimAtPath(root + "/HandFrictionMaterial")
        print(
            "friction",
            root,
            UsdPhysics.MaterialAPI(material).GetStaticFrictionAttr().Get(),
            UsdPhysics.MaterialAPI(material).GetDynamicFrictionAttr().Get(),
        )
    return simctx, scene


class Lab:
    def tensor(self, x):
        if isinstance(x, np.ndarray) and not x.flags.writeable:
            x = x.copy()
        return torch.as_tensor(x, device="cuda", dtype=torch.float32)

    def __init__(self, n):
        self.n = n
        self.sim, self.scene = build(n)
        a = self.robot = self.scene["robot"]
        self.ff = GravityCompensator(a)
        self.tips = torch.tensor([a.body_names.index(k) for k in meta["tcp"]], device="cuda")
        self.bases = torch.tensor([a.body_names.index(k) for k in meta["base"]], device="cuda")
        self.ids = torch.tensor(
            [[a.joint_names.index(k) for k in names] for names in meta["order"]], device="cuda"
        )
        self.fingers = [i for i, k in enumerate(a.joint_names) if "finger" in k]
        self.rows = torch.arange(n, device="cuda")
        self.home = a.data.default_joint_pos.clone()
        self.ctrl = Controller(device="cuda:0")
        assert (
            hashlib.sha256(Path("artifacts/best.pt").read_bytes()).hexdigest()
            == "6a1eab59e064d5be19b6071d3c4c1c850e8731dd41a1d0003610f110c3d33bbe"
        )
        print("joints", self.ids, "origin", self.scene.env_origins[:2])

    def reset(self, s, q, centers):
        self.s = torch.tensor(s, device="cuda", dtype=torch.long)
        self.idx = self.ids[self.s]
        self.others = self.ids[1 - self.s]
        self.full = self.home.clone().scatter_(1, self.idx, self.tensor(q))
        self.scene.reset()
        self.robot.write_joint_state_to_sim(self.full, torch.zeros_like(self.full))
        self.robot.set_joint_position_target(self.full)
        for j, a in enumerate(obj):
            o = self.scene["item" + str(j)]
            state = o.data.default_root_state.clone()
            state[:, :3] = self.tensor(centers[:, j] - a["origin"]) + self.scene.env_origins
            state[:, 3:7] = self.tensor(a["rotation"])
            state[:, 7:] = 0
            o.write_root_state_to_sim(state)
        self.sim.forward()
        self.scene.update(dt=1 / 60)
        self.base = self.tensor(np.c_[anchors[s], np.tile(quat(B), (self.n, 1))])
        self.link_ids = self.tips[self.s]
        self.q = self.robot.data.joint_pos.gather(1, self.idx)
        self.dq = self.robot.data.joint_vel.gather(1, self.idx)
        self.limits = self.tensor(limits)[self.s]
        self.mem = Memory(self.ctrl.meta, self.s)
        self.centers = self.tensor(centers)
        self.drift = self.tensor([0.0, 0.0]).repeat(self.n, 1)
        self.tick(self.q)
        print(
            "reset residual q,dq,FK",
            float((self.q - self.tensor(q)).abs().max()),
            float(self.dq.abs().max()),
            float((self.link()[:, :3] - self.world()[:, :3]).abs().max()),
        )

    def world(self):
        return compose(self.base, self.mem.fk(self.q))

    def link(self):
        p = self.robot.data.body_link_pose_w[self.rows, self.link_ids].clone()
        p[:, :3] -= self.scene.env_origins
        return p

    def tick(self, z):
        self.full.scatter_(1, self.idx, z)
        self.robot.set_joint_position_target(self.full)
        self.peak = torch.zeros_like(self.q)
        self.excess = torch.zeros_like(self.s, dtype=torch.float32)
        sub = []
        for _ in range(3):
            self.ff.apply()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=1 / 60)
            d = self.robot.data
            self.q = d.joint_pos.gather(1, self.idx)
            self.dq = d.joint_vel.gather(1, self.idx)
            self.peak = torch.maximum(self.peak, self.dq.abs())
            self.excess = torch.maximum(
                self.excess,
                torch.maximum(self.limits[:, :, 0] - self.q, self.q - self.limits[:, :, 1]).amax(1),
            )
            dev = (d.joint_pos - self.home).abs()
            self.drift = torch.maximum(
                self.drift,
                torch.stack([dev[:, self.fingers].amax(1), dev.gather(1, self.others).amax(1)], 1),
            )
            sub.append(self.q)
        self.sub = torch.stack(sub, 1)

    def inspect(self):
        print(
            "native TCP",
            self.link()[:2],
            "base",
            self.robot.data.body_link_pose_w[self.rows, self.bases[self.s]][:2],
        )
        for j, a in enumerate(obj):
            o = self.scene["item" + str(j)]
            state = o.data.root_state_w
            print(
                "mesh",
                a["name"],
                float(
                    (
                        state[:, :3]
                        - self.scene.env_origins
                        + self.tensor(a["origin"])
                        - self.centers[:, j]
                    )
                    .abs()
                    .max()
                ),
                float(state[:, 7:].abs().max()),
            )
        print("drift", self.drift.amax(0))
