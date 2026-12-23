from .geometry import *


class Guard:
    """Conservative proxies. Non-adjacent pair checks do not certify mesh-level self-clearance."""

    def __init__(self, lab, estimate):
        self.lab = lab
        self.s = lab.s
        T = lab.tensor
        self.centers = T(estimate)
        self.r = T(radii[1:])
        self.half = T(extent[0])
        self.A = T(A)[self.s]
        self.T = T(np.eye(4)).repeat(lab.n, 1, 1)
        self.T[:, :3, :3] = T(B)
        self.T[:, :3, 3] = T(anchors)[self.s]
        # Fill between the sparsely triangulated UR5 arm shaft sections.
        base = balls.copy()
        extra = []
        for a, b in ((3, 4), (7, 8)):
            for f in [0.2, 0.4, 0.6, 0.8]:
                k = base[:, a] * (1 - f) + base[:, b] * f
                k[:, 4] = 0.059 if a == 3 else 0.049
                extra.append(k)
        base = np.concatenate([base, np.stack(extra, 1)], 1)
        group = base[0, :, 0].astype(int)
        self.g = torch.tensor(group, device="cuda")
        self.p = T(base[:, :, 1:4])[self.s]
        self.radius = T(base[:, :, 4])[self.s]
        self.worldmask = (self.g >= 3) | ((self.g == 2) & (self.p[0, :, 0] < -0.15))
        self.a, self.b = torch.where((self.g[:, None] - self.g[None, :]) >= 4)
        self.other = self.points(T(home)[1 - self.s], True)
        self.other_radius = T(base[:, :, 4])[1 - self.s]

    def points(self, q, other=False):
        F = self.T.clone()
        if other:
            F[:, :3, 3] = self.lab.tensor(anchors)[1 - self.s]
            mats = self.lab.tensor(A)[1 - self.s]
            p = self.lab.tensor(balls[:, :, 1:4])[1 - self.s]
            p = torch.cat([p, self.p[:, 70:]], 1)
        else:
            mats = self.A
            p = self.p
        root = F.clone()
        root[:, :3, :2] *= -1
        fs = [root]
        co = q.cos()
        si = q.sin()
        z = torch.zeros_like(q)
        o = torch.ones_like(q)
        Z = torch.stack([co, -si, z, z, si, co, z, z, z, z, o, z, z, z, z, o], 2).view(len(q), 6, 4, 4)
        M = mats[:, :6] @ Z
        for i in range(6):
            F = F @ M[:, i]
            fs.append(F)
        fs.append(F @ mats[:, 6])
        x = torch.stack(fs, 1)[:, self.g]
        return (x[:, :, :3, :3] @ p[:, :, :, None]).squeeze(3) + x[:, :, :3, 3]

    def check(self, q):
        p = self.points(q)
        r = self.radius
        gap = (p[:, :, 2] - 0.75 - r).masked_fill(~self.worldmask, 10).amin(1)
        box = abs(p - self.centers[:, 0:1]) - self.half
        box = (box.clamp(min=0).norm(dim=2) + box.amax(2).clamp(max=0) - r).amin(1)
        ext = ((p[:, :, None] - self.centers[:, None, 1:]).norm(dim=3) - r[:, :, None] - self.r).amin(
            (1, 2)
        )
        own = ((p[:, self.a] - p[:, self.b]).norm(dim=2) - r[:, self.a] - r[:, self.b]).amin(1)
        cross = (
            torch.cdist(p, self.other, compute_mode="donot_use_mm_for_euclid_dist")
            - r[:, :, None]
            - self.other_radius[:, None]
        ).amin((1, 2))
        return torch.stack((gap, box, ext, own, cross), 1)
