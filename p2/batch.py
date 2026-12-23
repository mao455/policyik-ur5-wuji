"""Host-side paired experiment. D is inserted only by the independent test constructor."""

from . import out
from .service import request, estimate
from p1.cap_arm import *
from p1.guard import Guard
import pandas as pd


def experiment(lab, split, run):
    if split == "test":
        from .freeze import check

        check()
        assert not (out / "test_decisions.csv").exists()
    ids = range(80, 336) if split == "test" else range(80)
    pub = dict(np.load(out / "public.npz"))
    source = "test" if split == "test" else "dev"
    data = pd.read_csv(out / f"{source}_answers.csv").set_index("id")
    diag = np.load(out / "truth.npz")["centers"]
    choices = []
    plans = []
    for i in ids:
        s = int(pub["side"][i])
        k = int(pub["kind"][i])
        pref = quat(orientation(pub["yaw"][i]))[0]
        q = pub["q"][i]
        for mode in ["A", "B", "Aplus", "Bplus", "D"]:
            method = mode[0]
            p = (
                diag[i, k]
                if mode == "D"
                else data.loc[i, [method + c for c in "xyz"]].values.astype(float)
            )
            t = now()
            arm, r = request(
                lab.ctrl,
                p if np.isfinite(p).all() else None,
                pref,
                q,
                np.zeros(6),
                pub["jig"][i],
                s,
                k,
                mode.endswith("plus"),
            )
            ms = 1000 * (now() - t)
            j = r.selected if r is not None else -1
            choices.append(
                dict(
                    id=i,
                    mode=mode,
                    kind=k,
                    side=s,
                    proposal=j,
                    layout=i // 4,
                    start=i // 2 % 2,
                    reason="localization" if r is None else ("rejected" if j < 0 else "accepted"),
                    decision_ms=ms,
                )
            )
            if j < 0:
                continue
            row = dict(
                id=i,
                side=s,
                kind=k,
                proposal=j,
                mode="direct",
                method=mode,
                offset=r.offsets[j],
                original=r.geometric,
                score=r.evidence[j, 0],
                costs=r.evidence[:, 0].tolist(),
                allow=r.valid.tolist(),
                forecast=r.transition.min(1).tolist() if hasattr(r, "transition") else None,
            )
            for name, v in [
                ("q", q),
                ("obs", r.view.centers.flatten()),
                ("goal", r.paths[j].flatten()),
                ("ik", r.ik[j]),
            ]:
                row.update({name + str(l): a for l, a in enumerate(v)})
            plans.append(row)
    pd.DataFrame(choices).to_csv(out / f"{split}_decisions.csv", index=False)
    df = pd.DataFrame(plans)
    df.to_csv(out / f"{split}_plan.csv", index=False)
    print("locked", len(df))
    # All arms share the same frozen plant; distinct rows for all paired conditions.
    run(lab, df, split)


def end_to_end(lab, f, k, s, jig, pref, method, improved):
    # Called after RGB acquisition by the independent demonstration host.
    q = f["q"][s]
    p = estimate(f, f["q"], k, s, method)
    arm, r = request(lab.ctrl, p, pref, q, lab.dq[0].cpu().numpy(), jig, s, k, improved)
    if r is None or r.selected < 0:
        return "reject"
    guard = Guard(lab, r.view.centers[None])
    z = arm.tick(1, q, lab.dq[0].cpu().numpy())
    if (
        min(
            float(guard.check(lab.q).min()),
            float(guard.check(lab.q + (lab.tensor(z) - lab.q).clamp(-0.05, 0.05)).min()),
        )
        < 0.005
    ):
        return "protected"
    return "ready"
