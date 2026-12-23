"""Paired closed loops: independent single actors and batched rows receive their own feedback."""

from .cap_arm import *
from .demo import prepare
from .guard import Guard
from core import local


def agreement(lab):
    db = np.load(out / "truth.npz")
    idx = np.r_[0:4, 12:16]
    n = len(idx)
    assert lab.n == 2 * n
    ids = np.tile(idx, 2)
    lab.reset(db["side"][ids], db["q"][ids], db["centers"][ids])
    guard = Guard(lab, db["centers"][ids])
    arms = []
    requests = []
    for j, i in enumerate(idx):
        v = View(
            1,
            int(lab.s[j]),
            lab.q[j].cpu().numpy(),
            lab.dq[j].cpu().numpy(),
            db["centers"][i],
            int(db["kind"][i]),
        )
        arm = Arm(v, lab.ctrl)
        r = prepare(arm, v.centers[v.kind], quat(orientation(db["yaw"][i]))[0])
        assert r.status == "accepted"
        requests.append(r)
        arms.append(arm)
    w = lab.tensor(np.stack([r.paths[r.selected, 0] for r in requests]))
    mem = Memory(lab.ctrl.meta, lab.s[n:])
    q = lab.q[n:]
    mem.reset_rows(slice(None), q, local(lab.base[n:], w), mem.fk(q))
    records = []
    for frame_id in range(1, 21):
        singles = [
            arm.tick(frame_id, lab.q[j].cpu().numpy(), lab.dq[j].cpu().numpy())
            for j, arm in enumerate(arms)
        ]
        assert all(r.status == "running" for r in requests)
        q = lab.q[n:]
        fk_now = mem.fk(q)
        if frame_id > 1:
            mem.advance(fk_now)
        cmd = mem.integrate(lab.ctrl.act(mem.encode(q, lab.dq[n:], fk_now)))
        full = torch.cat([lab.tensor(np.array(singles)), cmd])
        assert (guard.check(lab.q + (full - lab.q).clamp(-0.05, 0.05)) > 0.005).all()
        lab.tick(full)
        assert all((guard.check(lab.sub[:, t]) > 0.005).all() for t in range(3))
        assert (lab.peak < 1.16).all() and (lab.excess < 0.001).all() and (lab.drift[:, 0] < 0.06).all()
        records.append(torch.cat([full, lab.q, lab.dq], 1))
    for _ in range(5):
        lab.tick(lab.q)
    y = torch.stack(records, 1).cpu().numpy()
    diff = np.abs(y[:n] - y[n:]).reshape(n, 20, 3, 6).max(3)
    print("20 ticks command/q/dq max absolute error per case", diff.max(1))
    np.savez(out / "agreement.npz", ids=idx, traj=y, maxerr=diff)
    assert diff[:, :, 0].max() < 0.001
