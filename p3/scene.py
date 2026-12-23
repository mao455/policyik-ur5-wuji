"""Task 27 mini-scene. No task runtime or formal sessions. Passive dynamic single ball."""

from p1.geometry import *
from . import root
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
    cfg.robot.spawn.activate_contact_sensors = True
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
        if j != 3:
            continue
        spawn = sim.UsdFileCfg(
            usd_path=a["path"],
            scale=tuple(a["scale"]),
            activate_contact_sensors=True,
        )
        spec = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object" + str(j),
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.23, 0.02, 0.76), rot=tuple(a["rotation"])),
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

        self.ball = self.scene["item3"]
        self.hand = torch.tensor(
            [
                [
                    a.joint_names.index(f"{side}_finger{i}_joint{j}")
                    for i in range(1, 6)
                    for j in range(1, 5)
                ]
                for side in ["right", "left"]
            ],
            device="cuda",
        )
        self.offset = self.tensor(obj[3]["origin"])
        pv = self.ball._physics_sim_view
        base = "/World/envs/env_*/Robot/"
        self.names = list(a.body_names)
        self.cv = pv.create_rigid_contact_view(base + "(" + "|".join(self.names) + ")")
        self.ballcv = pv.create_rigid_contact_view("/World/envs/env_*/Object3")
        actual = pv.create_rigid_body_view(base + "(" + "|".join(self.names) + ")")
        self.names = [k.split("/")[-1] for k in actual.prim_paths[: len(a.body_names)]]
        print(
            "sensors",
            self.cv.sensor_count,
            self.ballcv.sensor_count,
            self.ballcv.filter_count,
            "bodies",
            len(a.body_names),
            self.names,
        )
        assert self.cv.sensor_count == n * len(a.body_names)
        self.contact_ix = torch.tensor(
            [
                [
                    int(k.split("finger")[1][0]) if k.startswith(side + "_finger") else 0
                    for k in self.names
                ]
                for side in ["right", "left"]
            ],
            device="cuda",
        )
        prop = self.ball.root_physx_view
        info = {
            k: getattr(prop, k)()[0].tolist()
            for k in [
                "get_masses",
                "get_inertias",
                "get_coms",
                "get_material_properties",
                "get_contact_offsets",
                "get_rest_offsets",
            ]
        }
        print("ball properties", info)
        info.update(
            names=self.names,
            joint_names=a.joint_names,
            hand=self.hand.tolist(),
            order=self.ids.tolist(),
            limits=a.data.joint_pos_limits[0].tolist(),
        )
        (root / "physics.json").write_text(json.dumps(info, indent=2))

    def initial(self, s, q, centers, hand=None):
        self.s = torch.tensor(s, device="cuda", dtype=torch.long)
        self.idx = self.ids[self.s]
        self.hidx = self.hand[self.s]
        self.others = self.ids[1 - self.s]
        self.limits = self.tensor(limits)[self.s]
        self.full = self.home.clone().scatter_(1, self.idx, self.tensor(q))
        if hand is not None:
            self.full.scatter_(1, self.hidx, self.tensor(hand))
        self.scene.reset()
        self.robot.write_joint_state_to_sim(self.full, torch.zeros_like(self.full))
        self.robot.set_joint_position_target(self.full)
        # Only scene initialization. Free fall starts 3 mm above the table.
        state = self.ball.data.default_root_state.clone()
        state[:, :3] = self.tensor(centers) - self.offset + self.scene.env_origins
        state[:, 3:7] = self.tensor([1.0, 0, 0, 0])
        state[:, 7:] = 0
        self.ball.write_root_state_to_sim(state)
        self.sim.forward()
        self.scene.update(dt=1 / 60)
        self.base = self.tensor(np.c_[anchors[s], np.tile(quat(B), (self.n, 1))])
        self.link_ids = self.tips[self.s]
        self.mem = Memory(self.ctrl.meta, self.s)
        self.sense()
        self.raw = []
        for _ in range(15):
            self.tick(self.q, self.full.gather(1, self.hidx))
        self.settled = self.center.clone()
        print(
            "settled",
            self.center[:2],
            self.ball.data.root_state_w[:, 7:10].norm(dim=1).max().item(),
            "contacts",
            self.table[:2],
            self.ballforce[:2],
        )

    def sense(self):
        d = self.robot.data
        self.q = d.joint_pos.gather(1, self.idx)
        self.dq = d.joint_vel.gather(1, self.idx)
        self.h = d.joint_pos.gather(1, self.hidx)
        self.hv = d.joint_vel.gather(1, self.hidx)
        self.passive = (
            (d.joint_pos - self.home)
            .abs()
            .gather(1, torch.cat([self.others, self.hand[1 - self.s]], 1))
            .amax(1)
        )
        b = self.ball.data.root_state_w
        self.center = (
            b[:, :3] - self.scene.env_origins + apply(mat(b[:, 3:7]), self.offset.expand(self.n, 3))
        )

    def link(self):
        p = self.robot.data.body_link_pose_w[self.rows, self.link_ids].clone()
        p[:, :3] -= self.scene.env_origins
        return p

    def tick(self, z, hand):
        self.full.scatter_(1, self.idx, z)
        self.full.scatter_(1, self.hidx, hand)
        self.robot.set_joint_position_target(self.full)
        steps = []
        for _ in range(3):
            self.ff.apply()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=1 / 60)
            self.sense()
            self.cf = self.cv.get_net_contact_forces(dt=1 / 60).view(self.n, -1, 3).norm(dim=2)
            self.ballforce = self.ballcv.get_net_contact_forces(dt=1 / 60).view(self.n, 3)
            self.table = self.center[:, 2] - 0.75 - 0.02127
            b = self.ball.data.root_state_w
            # q,dq,h,dh,link,center,ballquat,velocity,ballnet,table,passive,link forces
            steps.append(
                torch.cat(
                    [
                        self.q,
                        self.dq,
                        self.h,
                        self.hv,
                        self.link(),
                        self.center,
                        b[:, 3:],
                        self.ballforce,
                        self.table[:, None],
                        self.passive[:, None],
                        self.cf,
                    ],
                    1,
                )
            )
        self.last = torch.stack(steps, 1)
        self.raw.append(self.last)
