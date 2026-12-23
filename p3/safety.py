"""Independent command and sensor interlocks, no object transform feedback."""

from .service import *
from .hand import load
from scipy.spatial import ConvexHull
from core import compose, mat


class Safety:
    def __init__(self, lab, estimate):
        self.lab = lab
        self.static = Guard(lab, scene(estimate))
        self.golf = lab.tensor(estimate)
        self.ok = torch.arange(len(self.static.g), device="cuda").ge(20) & torch.arange(
            len(self.static.g), device="cuda"
        ).lt(50)
        self.touch = lab.contact_ix[lab.s]
        self.lim = lab.robot.data.joint_pos_limits[lab.rows[:, None], lab.hidx]
        sides = []
        for s in (0, 1):
            meshes, joints = load(s)
            geom = []
            for name, parent, m, axis, bounds in joints[:15]:
                v = meshes[name].vertices
                geom.append((m, axis, np.asarray(v[ConvexHull(v).vertices])))
            sides.append(geom)
        self.origin = lab.tensor(
            np.array([[a[0] for a in items] for items in sides]).reshape(2, 3, 5, 4, 4)
        )[lab.s]
        axes = np.array([[a[1] for a in items] for items in sides]).reshape(2, 3, 5, 3)[:, :, :4]
        x, y, z = np.moveaxis(axes, -1, 0)
        zero = x * 0
        self.cross = lab.tensor(
            np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(2, 3, 4, 3, 3)
        )[lab.s]
        self.square = self.cross @ self.cross
        self.eye = lab.tensor(np.eye(3))
        points = [np.concatenate([a[2] for a in items]) for items in sides]
        ids = [np.repeat(np.arange(15), [len(a[2]) for a in items]) for items in sides]
        n = max(map(len, ids))
        self.vertex = lab.tensor(np.array([np.resize(v, (n, 3)) for v in points]))[lab.s]
        self.ids = torch.tensor(np.array([np.resize(i, n) for i in ids]), device="cuda")[lab.s]

    def gap(self, q, h, contact):
        g = self.static
        result = g.check(q)
        if contact:
            result[:, 2] = (
                ((g.points(q) - self.golf[:, None]).norm(dim=2) - g.radius - radii[3])
                .masked_fill(self.ok, 10)
                .amin(1)
            )
        # All convex hull vertices for movable fingers 1–3. Unchanged P2 table gap.
        pose = compose(self.lab.base, self.lab.mem.fk(q))
        ang = h[:, :12].reshape(-1, 3, 4, 1, 1)
        R = self.eye + ang.sin() * self.cross + (1 - ang.cos()) * self.square
        rot = self.origin[:, :, :, :3, :3].clone()
        rot[:, :, :4] = rot[:, :, :4] @ R
        ori = mat(pose[:, 3:])[:, None]
        x = pose[:, None, :3]
        levels = []
        for i in range(5):
            x = x + (ori @ self.origin[:, :, i, :3, 3:4]).squeeze(3)
            ori = ori @ rot[:, :, i]
            levels.append(torch.cat([ori[:, :, 2], x[:, :, 2:3]], 2))
        row = torch.stack(levels, 2).flatten(1, 2)[self.lab.rows[:, None], self.ids]
        floor = ((row[:, :, :3] * self.vertex).sum(2) + row[:, :, 3]).amin(1) - 0.75
        return torch.cat([result, floor[:, None]], 1)

    def post(self, stage, h):
        l = self.lab
        x = l.last
        q = x[:, :, :6]
        fingers = x[:, :, 12:32]

        def excess(q, b):
            return torch.maximum(q - b[:, None, :, 1], b[:, None, :, 0] - q).amax((1, 2))

        flags = [
            ~x.isfinite().all((1, 2)),
            x[:, :, 6:12].abs().amax((1, 2)) > 1.16,
            excess(q, l.limits) > 0.001,
            x[:, :, 76].amax(1) > 0.005,
            fingers[:, :, 12:].abs().amax((1, 2)) > 0.06,
            (fingers - h[:, None]).abs().amax((1, 2)) > (0.06 if stage == 0 else 0.22),
            x[:, :, 32:52].abs().amax((1, 2)) > 4.5,
            excess(fingers, self.lim) > 0.001,
            x[:, :, 77:]
            .masked_fill(((self.touch > 0) & (self.touch < 4) & (stage >= 2))[:, None], 0)
            .amax((1, 2))
            > 0.01,
            x[:, :, 77:].amax((1, 2)) > 6,
        ]
        bits = torch.stack(flags, 1)
        return torch.where(bits.any(1), bits.long().argmax(1) + 10, 0)


REASONS = [
    "running",
    "vision",
    "filter",
    "pre_timeout",
    "enter_timeout",
    "command",
    "measured",
    "stale",
    "invalid",
    "reject",
    "nonfinite",
    "speed",
    "limit",
    "passive",
    "idle_fingers",
    "tracking",
    "finger_speed",
    "finger_limit",
    "forbidden_contact",
    "force",
]
