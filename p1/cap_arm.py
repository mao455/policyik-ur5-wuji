"""One immutable scene observation per request, with independent command memory per row."""

from .geometry import *
from dataclasses import dataclass, replace
from time import perf_counter as clock
from types import SimpleNamespace


@dataclass(frozen=True)
class View:
    frame: int
    side: int
    q: np.ndarray
    dq: np.ndarray
    centers: np.ndarray
    kind: int
    budget: int = 107
    authorized: bool = True
    uncertainty: float = 0.003


def angles(n):
    a = [0, 15, -15, 45, -45, 90, -90, 180]
    while len(a) < n:
        b = np.sort(np.mod(a, 360))
        gaps = np.diff(np.r_[b, b[0] + 360])
        i = gaps.argmax()
        a.append((b[i] + gaps[i] / 2 + 180) % 360 - 180)
    return np.array(a[:n])


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def now():
    sync()
    return clock()


def work(p, s):
    return p[:, :3] + (rotation(p[:, 3:]) @ D[s, :, None])[:, :, 0]


def targets(center, s, kind, theta):
    R = orientation(theta)
    k = np.broadcast_to(center, (len(R), 3)).copy()
    k[:, 2] += radii[kind] + 0.030 + 0.022 + 0.030
    p = frame(k - R @ D[s], R)
    down = p.copy()
    down[:, 2] -= 0.03
    return np.stack((p, down, p), 1)


def np_fk(q, s):
    F = fk(q, s)[:, 7]
    return frame(F[:, :3, 3], F[:, :3, :3])


def at_target(views, paths):
    v = views
    s = np.repeat(v.side, len(paths))
    f = fk(np.repeat(v.q[None], len(paths), 0), s)
    t = paths[:, 1]
    f[:, 7, :3, 3] = t[:, :3]
    f[:, 7, :3, :3] = rotation(t[:, 3:])
    return clearance(f, s, np.repeat(v.centers[None], len(paths), 0), True)


def score(v, path, off):
    # Multiple native seeds, continuous continuation to the closest point and back.
    n = len(path)
    seeds = np.array(
        [
            v.q,
            home[v.side] + [0, 0, 0, 0, 0, 2.6],
            home[v.side] - [0, 0, 0, 0, 0, 2.6],
            v.q + [0, 0.9, -1.8, 0.9, 0, 0],
        ]
    )
    s = np.full(n * len(seeds), v.side)
    pp = np.tile(path, (len(seeds), 1, 1))
    scene = np.broadcast_to(v.centers, (len(s), 5, 3))
    seed = seeds.repeat(n, 0)
    q0 = solve(seed, s, pp[:, 0, :3], rotation(pp[:, 0, 3:]), 25)
    q1 = solve(q0, s, pp[:, 1, :3], rotation(pp[:, 1, 3:]), 10)
    q2 = solve(q1, s, pp[:, 2, :3], rotation(pp[:, 2, 3:]), 10)
    err = np.zeros(len(s))
    clear = np.full(len(s), 10.0)
    margin = np.full(len(s), 10.0)
    for i, q in enumerate([q0, q1, q2]):
        F = fk(q, s)
        e = (
            norm(F[:, 7, :3, 3] - pp[:, i, :3])
            + norm(
                Rot.from_matrix(F[:, 7, :3, :3] @ rotation(pp[:, i, 3:]).transpose(0, 2, 1)).as_rotvec()
            )
            * 0.25
        )
        err = np.maximum(err, e)
        margin = np.minimum(margin, np.minimum(q - limits[s, :, 0], limits[s, :, 1] - q).min(1))
        clear = np.minimum(clear, clearance(F, s, scene))
    for a in (0.25, 0.5, 0.75):
        clear = np.minimum(clear, clearance(fk(v.q + a * (q0 - v.q), s), s, scene))
    dist = abs(q0 - v.q).max(1)
    adjust = np.maximum(abs(q1 - q0).max(1), abs(q2 - q1).max(1))
    sv = np.linalg.svd(jac(fk(q0, s)), compute_uv=False)[:, -1]
    risk = (
        100 * (err > 0.003)
        + 25 * (clear < 0.004)
        + 10 * (adjust > 0.55)
        + 4 * (dist > v.budget / 20 - 0.35)
    )
    cost = (
        risk
        + dist
        + 0.3 * norm(q0 - v.q)
        + adjust * 2
        + np.tile(abs(off), len(seeds)) / 180 * 0.7
        + 0.06 / (sv + 0.05)
        + 0.03 / (margin + 0.03)
        - clear.clip(-0.1, 0.1) * 3
        + err
    )
    idx = cost.reshape(len(seeds), n).argmin(0) * n + np.arange(n)
    return np.column_stack((cost, err, clear, margin, dist, adjust, sv))[idx], q0[idx]


def one_step(ctrl, v, path):
    n = len(path)
    side = torch.full((n,), v.side, device=ctrl.device)
    m = Memory(ctrl.meta, side)
    q = m.tensor(v.q.copy()).repeat(n, 1)
    g = m.tensor(to_local(path[:, 0], v.side))
    cur = m.fk(q)
    m.reset_rows(slice(None), q, g, cur)
    a = ctrl.act(m.encode(q, m.tensor(v.dq.copy()).repeat(n, 1), cur))
    z = m.integrate(a)
    # Command-space FK only. This is not an estimate of the next measured state.
    from core import error

    diff = error(m.fk(z), g) - error(cur, g)
    return torch.cat((m.sat.float().mean(1, True), abs(z - q).amax(1, True), diff), 1).cpu().numpy()


def rejected(reason, view):
    return SimpleNamespace(
        status="rejected", reason=reason, view=view, selected=-1, paths=[], valid=[], timing=[0] * 4
    )


class Arm:
    def __init__(self, view, ctrl, n=8, selector=None, observe=None):
        self.observe = observe
        if not isinstance(n, int) or not 1 <= n <= 360:
            raise ValueError("invalid proposal count")
        self.v = replace(
            view, **{k: np.array(getattr(view, k), copy=True) for k in ["q", "dq", "centers"]}
        )
        self.ctrl = ctrl
        for x in (self.v.q, self.v.dq, self.v.centers):
            x.setflags(write=False)
        self.n = n
        self.selector = selector
        self.active = None

    def assess(self, position_hint_W, orientation_hint_W=None, intent="sphere_top", palm_hint_W=None):
        v = self.v
        t0 = now()
        try:
            c = np.asarray(position_hint_W, float)
        except (TypeError, ValueError):
            return rejected("invalid center", v)
        if v.side not in (0, 1) or v.centers.shape != (5, 3) or not np.isfinite(v.centers).all():
            return rejected("invalid scene", v)
        if (
            v.q.shape != (6,)
            or v.dq.shape != (6,)
            or not np.isfinite(v.q).all()
            or not np.isfinite(v.dq).all()
        ):
            return rejected("invalid feedback", v)
        if ((v.q < limits[v.side, :, 0] - 0.001) | (v.q > limits[v.side, :, 1] + 0.001)).any():
            return rejected("joint limits", v)
        if (abs(v.dq) > 1.16).any():
            return rejected("excess speed", v)
        if c.shape != (3,) or not np.isfinite(c).all():
            return rejected("invalid center", v)
        if intent != "sphere_top":
            return rejected("unknown intent", v)
        if v.kind not in range(1, 5) or not 0 <= v.uncertainty <= 0.04:
            return rejected("unknown size or uncertainty", v)
        if not v.authorized or v.budget < 5:
            return rejected("guard or budget", v)
        near = norm(v.centers[1:] - c) < 0.065
        if near.sum() != 1 or not near[v.kind - 1]:
            return rejected("ambiguous center", v)
        cur = fk(v.q[None], np.array([v.side]))[0, 7, :3, :3]
        try:
            pref = cur if orientation_hint_W is None else rotation(orientation_hint_W)
            if pref.shape != (3, 3):
                raise ValueError()
            if palm_hint_W is not None:
                hint = np.asarray(palm_hint_W, float)
                if hint.shape != (7,) or not np.isfinite(hint).all():
                    raise ValueError()
                pref = rotation(hint[3:])
        except (ValueError, TypeError, IndexError):
            return rejected("invalid pose or quaternion", v)
        z = pref[:2, 2]
        if norm(z) < 1e-6:
            z = cur[:2, 2]
        yaw = np.degrees(np.arctan2(*z)) if norm(z) > 1e-6 else 0.0
        off = angles(self.n)
        path = targets(c, v.side, v.kind, yaw + off)
        if (
            palm_hint_W is not None
            and norm(hint[:3] - path[0, 0, :3]) < 1e-6
            and np.allclose(pref, orientation(yaw)[0])
        ):
            path[0, :, 3:] = hint[3:]
            path[0, :, :3] += hint[:3] - path[0, 0, :3]
        t1 = now()
        # Use only the supplied estimate to describe the target sphere.
        estimates = v.centers.astype(float, copy=True)
        estimates[v.kind] = c
        v = replace(v, centers=estimates)
        gap = at_target(v, path)
        valid = gap >= 0.005 + v.uncertainty
        reasons = np.where(valid, "", "insufficient hand clearance")
        t2 = now()
        evidence, ik = score(v, path, off)
        t3 = now()
        aux = one_step(self.ctrl, v, path)
        t4 = now()
        j = int(np.argmin(np.where(valid, evidence[:, 0], np.inf))) if valid.any() else -1
        req = SimpleNamespace(
            view=v,
            source=self.v,
            paths=path,
            preferred=orientation_hint_W,
            center=c.copy(),
            evidence=evidence,
            ik=ik,
            aux=aux,
            offsets=off,
            valid=valid,
            reason=reasons,
            clearance=gap,
            selected=j,
            geometric=j,
            timing=np.diff([t0, t1, t2, t3, t4]) * 1000,
            projection=float(np.degrees(Rot.from_matrix(orientation(yaw)[0] @ pref.T).magnitude())),
            status="proposed" if j >= 0 else "rejected",
        )
        req.original_paths = path.copy()
        req.original_paths.setflags(write=False)
        if self.selector and j >= 0:
            req.selected = self.selector(req)
        return req

    def reach_best(self, request, current=None):
        v = current if current is not None else (self.observe() if self.observe else self.v)
        old = getattr(request, "source", request.view)
        if self.active is not None:
            self.active.status = "superseded"
            if hasattr(self.active, "mem"):
                del self.active.mem
            self.active = None
        if request.selected < 0:
            request.status = "rejected"
            return request
        j = request.selected
        if hasattr(request, "original_paths") and not np.array_equal(
            request.paths, request.original_paths
        ):
            return rejected("modified proposal", v)
        if j >= len(request.valid) or not request.valid[j]:
            return rejected("filtered", v)
        if (
            old.side != self.v.side
            or not old.authorized
            or old.budget < 5
            or old.uncertainty != v.uncertainty
            or not all(np.isfinite(a).all() for a in (v.q, v.dq, v.centers))
            or old.frame != v.frame
            or not v.authorized
            or old.side != v.side
            or old.kind != v.kind
            or old.budget > v.budget
            or norm(v.q - old.q) > 0.001
            or norm(v.dq - old.dq) > 0.01
            or abs(v.centers - old.centers).max() > 0.001
        ):
            return rejected("stale observation", v)
        request.status = "accepted"
        request.target = request.paths[j, 0].copy()
        self.active = request
        return request

    def prepare_grasp(
        self, position_hint_W, orientation_hint_W=None, intent="sphere_top", palm_hint_W=None
    ):
        return self.reach_best(self.assess(position_hint_W, orientation_hint_W, intent, palm_hint_W))

    def reach_exact(self, palm_W):
        if self.active is not None:
            self.active.status = "superseded"
            if hasattr(self.active, "mem"):
                del self.active.mem
            self.active = None
        try:
            p = np.asarray(palm_W, float)
        except (ValueError, TypeError):
            return rejected("invalid exact pose", self.v)
        if p.shape != (7,) or not np.isfinite(p).all():
            return rejected("invalid exact pose", self.v)
        try:
            rotation(p[3:])
        except ValueError:
            return rejected("invalid exact quaternion", self.v)
        paths = np.tile(p, (1, 3, 1))
        if at_target(self.v, paths)[0] < 0.005:
            return rejected("guard", self.v)
        return self.reach_best(SimpleNamespace(paths=paths, selected=0, valid=[True], view=self.v))

    def tick(self, frame, q, dq, protect=False):
        if getattr(self, "last_frame", -1) >= frame:
            raise ValueError("duplicate observation")
        self.last_frame = frame
        a = self.active
        if a is not None and getattr(a, "target", None) is not None:
            if not np.array_equal(a.paths[a.selected, 0], a.target):
                protect = True
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            if a:
                a.status = "invalid observation"
                if hasattr(a, "mem"):
                    del a.mem
            self.active = None
            raise ValueError("non-finite observation, external stop required")
        if (
            a is not None
            and a.status == "accepted"
            and (frame != a.view.frame or norm(q - a.view.q) > 0.001 or norm(dq - a.view.dq) > 0.01)
        ):
            protect = True
        bounds = limits[self.v.side]
        if (
            np.max(abs(np.asarray(dq))) > 1.16
            or np.any(q < bounds[:, 0] - 0.001)
            or np.any(q > bounds[:, 1] + 0.001)
        ):
            protect = True
        if a is None or protect:
            if a:
                a.status = "protected"
                if hasattr(a, "mem"):
                    del a.mem
            self.active = None
            return np.array(q, copy=True)
        if a.status == "accepted":
            a.target = a.paths[a.selected, 0].copy()
            a.mem = Memory(self.ctrl.meta, torch.tensor([self.v.side], device=self.ctrl.device))
            m = a.mem
            q0 = m.tensor(q).reshape(1, 6)
            m.reset_rows(
                slice(None), q0, m.tensor(to_local(a.paths[a.selected, :1], self.v.side)), m.fk(q0)
            )
            a.steps = a.streak = 0
            a.status = "running"
        m = a.mem
        qi = m.tensor(q).reshape(1, 6)
        p = m.fk(qi)
        m.advance(p)
        if hasattr(a, "center"):
            ki = work(world_frame(p.cpu().numpy(), self.v.side), self.v.side)
            kt = work(a.paths[a.selected, :1], self.v.side)
            k_ok = norm(ki - kt)[0] <= 0.010
        else:
            k_ok = True
        a.streak = (
            a.streak + 1
            if (
                a.steps > 0
                and k_ok
                and m.err[0, 0] <= 0.01
                and m.err[0, 1] <= np.deg2rad(2)
                and max(abs(np.asarray(dq))) <= 0.10
            )
            else 0
        )
        a.actual = world_frame(p.cpu().numpy(), self.v.side)[0]
        if a.streak >= 5 or a.steps >= a.view.budget:
            a.status = "reached" if a.streak >= 5 else "timeout"
            self.active = None
            del a.mem
            return np.array(q, copy=True)
        a.steps += 1
        return m.integrate(self.ctrl.act(m.encode(qi, m.tensor(dq).view(1, 6), p)))[0].cpu().numpy()
