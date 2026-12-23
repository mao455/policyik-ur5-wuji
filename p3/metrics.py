"""Audit channel. Process raw samples only after all actuation is done."""

from .service import *
from .safety import REASONS
from . import root
import pandas as pd, sys


def metrics(mode):
    f = pd.read_csv(root / f"{mode}_plan.csv")
    a = np.load(root / f"{mode}.npz")
    r = a["traj"][:, 45:]
    u = a["control"]
    start = a["start"]
    tags = a["fingers"]
    e = CUT * 3
    assert len(f) == len(r) and e[-1] == r.shape[1]
    rows = []
    for i, b in f.iterrows():
        x = r[i]
        pos = x[:, 59:62]
        rel = np.einsum("ij,ijk->ik", pos - x[:, 52:55], rotation(x[:, 55:59])) * 1e3
        height = (pos[:, 2] - start[i, 2]) * 1e3
        dz = pos[:, :2] - start[i, :2]
        xy = norm(dz - [b.dx, b.dy]) * 1000
        side = abs(dz[:, 1]) * 1000
        slip = norm(rel - rel[e[3] - 1])
        f1 = x[:, 77:][:, tags[i] == 1].max(1)
        f2 = x[:, 77:][:, np.isin(tags[i], [2, 3])].max(1)
        opposed = (f1 > 0.01) & (f2 > 0.01)
        touch = (f1 > 0.01) | (f2 > 0.01)
        flag = u[i, :, -7].astype(int)
        code = flag[-1]
        tick = np.flatnonzero(flag)[0] if code else CUT[-1]
        pre = tick >= CUT[0]
        reached = tick >= CUT[2]
        closed = tick >= CUT[3] and opposed[e[3] - 12 : e[3]].mean() >= 0.75
        lift = closed and height[e[3] : e[4]].max() >= 50 and tick >= CUT[4]
        # Start at the first crossing, forbid loss of support at any physics step.
        cross = e[3] + np.argmax(height[e[3] : e[4]] >= 50)
        held = (
            lift
            and tick >= CUT[5]
            and (height[e[5] - 60 : e[5]] >= 50).all()
            and touch[cross : e[5]].all()
            and slip[e[3] : e[5]].max() <= 15
            and height[cross : e[5]].min() >= 40
        )
        transport = (
            held
            and tick >= CUT[6]
            and (height[e[5] : e[6]] >= 50).all()
            and touch[e[5] : e[6]].all()
            and slip[e[5] : e[6]].max() <= 15
        )
        stable = (
            transport
            and code == 0
            and touch[e[6] :].all()
            and height[e[6] :].min() >= 50
            and slip[e[6] :].max() <= 15
            and xy[-30:].max() <= 15
            and side[-30:].max() <= 10
            and norm(pos[-30:] - pos[-1]).max() <= 0.005
            and opposed[e[5] :].mean() >= 0.9
        )
        why = (
            REASONS[code]
            if code
            else "success"
            if stable
            else "closure"
            if not closed
            else "lift"
            if not lift
            else "hold"
            if not held
            else "transport"
            if not transport
            else "end"
        )
        stage = STAGES[np.searchsorted(CUT, tick, side="right")] if code else why
        t = max(1, min(tick * 3 + 3, len(x)))
        actual = x[:t]
        q5 = actual[:, 4] * (1 - 2 * b.side)
        q5_switch = q5[(e[:-1] - 1)[e[:-1] <= t]]
        out = lambda a: (a < 0.12) | (a > 3.02)
        gapidx = int(u[i, min(tick, len(flag) - 1), 45:63].argmin() % 6)
        h = height[e[3] : e[4]]
        band = x[e[3] : e[4], 52:54] * 1000
        control = u[i]
        item = dict(
            row=i,
            returned=b.reject != 1,
            executed=b.reject == 0,
            pre=pre,
            reached=reached,
            closed=closed,
            lift=lift,
            held=held,
            transport=transport,
            success=stable,
            reason=why,
            protection=code >= 5,
            stage=stage,
            tick=tick,
            duration=tick / 20,
            guard_idx=gapidx,
            min_table_mm=control[: max(1, tick), 62].min() * 1000,
            max_force=actual[:, 77:].max(),
            max_speed=np.abs(actual[:, 6:12]).max(),
            max_hand_speed=np.abs(actual[:, 32:52]).max(),
            passive=actual[:, 76].max(),
            q5_min=q5.min(),
            q5_max=q5.max(),
            q5_neg=(q5 < 0).any(),
            q5_out=out(q5).any(),
            q5_switch_out=out(q5_switch).any(),
            q5_sw_n=len(q5_switch),
            q5_sw_bad=out(q5_switch).sum(),
            q5_sw_neg=(q5_switch < 0).sum(),
            q5_start=q5[0],
            init_error=norm(np.array([b.p0, b.p1, b.p2]) - start[i]) * 1e3,
            first_force=(np.argmax(touch) / 60 if touch.any() else np.nan),
            opposed=opposed[e[5] :].mean() if held else np.nan,
            force_thumb=f1[e[3] - 12 : e[3]].mean() if reached else np.nan,
            force_opp=f2[e[3] - 12 : e[3]].mean() if reached else np.nan,
            lift_wobble=norm(np.diff(band[2::3], axis=0)).max() if tick >= CUT[4] else np.nan,
            lift_peak=h.max() if tick >= CUT[4] else np.nan,
            hold_min=height[e[5] - 60 : e[5]].min() if tick >= CUT[5] else np.nan,
            slip=slip[e[3] : t].max() if t > e[3] else np.nan,
            tail_xy=xy[-30:].max() if not code else np.nan,
            tail_lateral=side[-30:].max() if not code else np.nan,
            tail_h=height[-30:].min() if not code else np.nan,
            tail_dx=dz[-1, 0] * 1e3 if not code else np.nan,
        )
        for label, k in [("enter", 2), ("lifted", 5)]:
            for j in range(3):
                item[label + str(j)] = rel[e[k] - 1, j] if tick >= CUT[k] else np.nan
        rows.append(item)
    d = pd.concat([f, pd.DataFrame(rows)], axis=1)
    d.to_csv(root / f"{mode}_results.csv", index=False)
    print(
        mode,
        d.groupby(["group", "rule", "method"])[
            "executed pre reached closed lift held transport success protection".split()
        ]
        .sum()
        .to_string(),
    )
    print(pd.crosstab(d.method, d.reason))
    print("wobble", d.groupby(["method", "success"]).lift_wobble.median())
    return d


if __name__ == "__main__":
    for name in sys.argv[1:]:
        metrics(name)
