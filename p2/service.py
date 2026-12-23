"""Causal service. No layout ID, fixture truth, rollout results or simulator observations other than joint feedback."""

from .vision import estimate
from p1.cap_arm import *
from p1.guard import Guard
from p1.demo import prepare


def transition(r):
    """Use the P1 guard on 17 IK continuation points."""
    s = r.view.side
    q = r.ik
    n = len(q)
    side = np.full(n, s)
    q1 = solve(q, side, r.paths[:, 1, :3], rotation(r.paths[:, 1, 3:]), 12)
    q2 = solve(q1, side, r.paths[:, 2, :3], rotation(r.paths[:, 2, 3:]), 12)
    seq = np.concatenate((np.linspace(q, q1, 9), np.linspace(q1, q2, 9)[1:]), axis=0)
    T = lambda a: torch.tensor(a, device="cuda", dtype=torch.float32)
    lab = SimpleNamespace(n=n, s=torch.tensor(side, device="cuda"), tensor=T)
    # Compute the full arm gaps on all waypoints together.
    lab = SimpleNamespace(n=len(seq) * n, s=lab.s.repeat(len(seq)), tensor=T)
    proxy = Guard(lab, np.repeat(r.view.centers[None], len(seq) * n, 0))
    gaps = proxy.check(T(seq.reshape(-1, 6))).view(len(seq), n, 5).amin(0).cpu().numpy()
    return gaps


def select(r):
    r.transition = transition(r)
    gap = r.transition.min(1)
    cost = r.evidence[:, 0]
    # Only change the decision if an exposed transition has a comparable alternative.
    valid = r.valid & (r.evidence[:, 1] < 0.003) & (gap >= 0.008) & (cost <= cost[r.geometric] + 3.0)
    if gap[r.geometric] < 0.008 and valid.any():
        return int(np.argmin(np.where(valid, cost + np.abs(r.offsets) / 90, np.inf)))
    return r.geometric


def request(ctrl, p_est, q_pref, q, dq, jig, s, k, improved):
    if p_est is None:
        return None, None
    scene = jig.copy()
    scene[k] = p_est
    view = View(1, s, q, dq, scene, k)
    arm = Arm(view, ctrl, selector=select if improved else None)
    return arm, prepare(arm, p_est, q_pref)
