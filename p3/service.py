"""Public one-request service. Its only inputs are robot state and estimates."""

from p1.cap_arm import *
from p2.service import select
from p1.guard import Guard

K = np.array([79.0, 21.0, 121.0])
OFF = np.array(
    [[0, 0, 0], [0, 0, 3], [0, 0, -3], [0, 3, 0], [0, -3, 0], [2, 0, 0], [-2, 0, 0], [-2, 2, 2]]
)
STAGES = ["pre", "shape", "enter", "close", "lift", "hold", "shift", "end"]
TICKS = [107, 24, 56, 28, 92, 24, 108, 16]
CUT = np.cumsum(TICKS)


def schedule():
    for stage, n in enumerate(TICKS):
        for i in range(n):
            t = min(1.0, (i + 1) / [1, 18, 44, 20, 82, 1, 100, 1][stage])
            yield stage, i, t * t * (3 - 2 * t)


def handprogram(s):
    h = np.zeros((len(s), 20))
    h[:, 0] = 0.10
    a = h.copy()
    a[:, :12] = [1.56, -0.032, -0.405, -0.437, 0.66, 0.20, 0.34, 0.26, 0.81, -0.02, 0.22, 0.16]
    a[:, [5, 9]] *= 1 - 2 * s[:, None]
    b = a.copy()
    b[:, 1:3] = [-0.105 + 0.086 * 1.34, -0.16]
    b[:, 4] += 0.195 * 1.34
    b[:, 8] += 0.185 * 1.34
    return np.stack([h, a, b], 1)


def scene(c):
    o = np.full((len(c), 5, 3), 9.0)
    o[:, 3] = c
    return o


class ShiftArm(Arm):
    def __init__(self, v, ctrl, scheduler=None, single=False):
        super().__init__(v, ctrl, selector=select)
        self.scheduler = scheduler
        self.single = single

    def propose(self, p, pref, intent, d):
        d = np.asarray(d, float)
        if d.shape != (3,) or not np.isfinite(d).all() or abs(norm(d) - 0.1) > 1e-6 or abs(d[2]) > 1e-6:
            return rejected("invalid direction", self.v)
        r = self.assess(p, pref, intent)
        if r.selected < 0:
            return r
        s = self.v.side
        # Same P2 yaws, neutral approach height, 30mm transition and four-seed score.
        # Shift XY to align the new workpoint before forming the hand.
        R = rotation(r.paths[:, 0, 3:])
        k = K * [1, 1 - 2 * s, 1] * 0.001
        xy = p - (R @ k)
        r.paths[:, :, :2] = xy[:, None, :2]
        r.original_paths = r.paths.copy()
        r.original_paths.setflags(write=False)
        r.clearance = at_target(r.view, r.paths)
        r.valid = r.clearance >= 0.005 + r.view.uncertainty
        if not r.valid.any():
            return rejected("hand clearance", self.v)
        r.evidence, r.ik = score(r.view, r.paths, r.offsets)
        r.geometric = int(np.where(r.valid, r.evidence[:, 0], np.inf).argmin())
        r.selected = select(r)
        r.contact = np.c_[xy, r.paths[:, 0, 3:]]
        r.k = k
        r.d = d
        return r

    def pick_and_shift(self, position_hint_W, orientation_hint_W, intent, displacement_W):
        r = self.propose(position_hint_W, orientation_hint_W, intent, displacement_W)
        if r.selected < 0:
            return r
        if self.single:
            r.selected = 0
        r = self.reach_best(r)
        if r.status == "accepted" and self.scheduler is not None:
            self.scheduler(r)
        return r


def candidates(r, group):
    s = r.view.side
    idx = np.arange(8) if group == "yaw" else np.full(8, r.selected)
    k = np.tile(r.k, (8, 1))
    if group == "local":
        k += OFF * [1, 1 - 2 * s, 1] * 0.001
    approach = r.paths[idx, 0]
    contact = r.contact[idx].copy()
    contact[:, :3] = r.center - (rotation(contact[:, 3:]) @ k[:, :, None])[:, :, 0]
    lift = contact.copy()
    lift[:, 2] += 0.082
    end = lift.copy()
    end[:, :3] += r.d
    return idx, k, np.stack([approach, contact, lift, end], 1)


def lookahead(r, idx, paths):
    # Independent geometric diagnostic only. No rollout data.
    s = np.full(len(idx), r.view.side)
    q = r.ik[idx]
    seq = []
    err = 0
    for a, b in zip(paths.transpose(1, 0, 2), paths.transpose(1, 0, 2)[1:]):
        for t in np.linspace(0.125, 1, 8):
            g = a + t * (b - a)
            q = solve(q, s, g[:, :3], rotation(g[:, 3:]), 7)
            seq.append(q)
            err = np.maximum(err, norm(fk(q, s)[:, 7, :3, 3] - g[:, :3]))
    seq = np.stack(seq)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device="cuda")
    lab = SimpleNamespace(
        n=seq.size // 6, s=torch.tensor(np.tile(s, len(seq)), device="cuda"), tensor=T
    )
    g = Guard(lab, np.repeat(r.view.centers[None], lab.n, 0))
    gaps = g.check(T(seq.reshape(-1, 6))).view(len(seq), len(s), 5).amin(0).cpu().numpy()
    clear = gaps[:, [0, 3, 4]].min(1)
    margin = np.minimum(seq - limits[s, :, 0], limits[s, :, 1] - seq).min((0, 2))
    cost = (
        r.evidence[idx, 0]
        + 100 * (err > 0.003)
        + 25 * (clear < 0.005)
        + 0.12 / (margin + 0.03)
        - clear.clip(-0.10, 0.1) * 12
    )
    return np.c_[cost, clear, margin, err]
