"""Analysis only. One row per layout × side × direction, clustering over layouts."""

from .metrics import *


def select_repeat():
    choices = []
    result = []
    for name in ("yaw32", "local32"):
        d = metrics(name)
        z = np.load(root / f"{name}.npz")
        tr = z["traj"]
        paired = []
        for i, a in d.groupby("id"):
            f = a.pivot(index="j", columns="dir", values="success").astype(float)
            common = f.mean(axis=1).idxmax()
            select = f.idxmax()
            diff = f.max().mean() - f.mean(axis=1).max()
            # Include common, direction-specific optimum and a contrasting arrival if possible.
            jj = list(dict.fromkeys([common, select[1], select[-1]]))
            if len(jj) == 3:
                common = select[1]
                jj = [select[1], select[-1]]
            if len(jj) < 2:
                for j in [*a[a.reached & ~a.success].j, *a.j]:
                    if j not in jj:
                        jj.append(j)
                        break
            assert len(jj) == 2
            for j in jj:
                choices.append(
                    dict(
                        id=i,
                        group=a.group.iloc[0],
                        angle_id=a[a.j == j].angle_id.iloc[0],
                        j=j,
                        common=j == common,
                        plus=j == select[1],
                        minus=j == select[-1],
                    )
                )
            for j, g in a.groupby("j"):
                l, r = g.sort_values("dir", ascending=False).row
                t = 45 + 3 * CUT[5]
                x, y = tr[l, :t], tr[r, :t]
                err = norm(x[:, 59:62] - y[:, 59:62]) * 1e3
                h = norm(
                    g[["lifted0", "lifted1", "lifted2"]].values[0]
                    - g[["lifted0", "lifted1", "lifted2"]].values[1]
                )
                paired.append(
                    dict(
                        id=i,
                        j=j,
                        start=err[44],
                        ball_max=err.max(),
                        end_ball=err[-1],
                        end_rel=h,
                        held=g.held.all(),
                        qdiff=abs(x[-1, :6] - y[-1, :6]).max(),
                        both=g.success.all(),
                        different=g.success.nunique() > 1,
                        plus=g.loc[l, "success"],
                        minus=g.loc[r, "success"],
                    )
                )
            for direction, t in a.groupby("dir"):
                geom = int(t.pick.iloc[0]) if name == "yaw32" else 0
                reachable = t[t.reached]
                result.append(
                    dict(
                        layout=i // 2,
                        id=i,
                        group=t.group.iloc[0],
                        dir=direction,
                        S1=t[t.j == 0].success.iloc[0],
                        geometry=t[t.j == geom].success.iloc[0],
                        lookahead=t.loc[t.future0.idxmin(), "success"],
                        any=t.success.any(),
                        multi=len(reachable) > 1,
                        mixed=reachable.success.nunique() > 1,
                        separate=f.max().mean(),
                        common=f.mean(axis=1).max(),
                        delta=diff,
                    )
                )
        a = pd.DataFrame(paired)
        a.to_csv(root / f"{name}_prefix.csv", index=False)
        print(
            name,
            "both held",
            a.held.sum(),
            "matched",
            ((a.end_rel < 1) & a.held).sum(),
            "directional",
            a[a.different & a.held].round(3).to_string(index=False),
        )
    d = pd.DataFrame(result)
    d.to_csv(root / "oracles.csv", index=False)
    print(d.groupby("group")[["S1", "geometry", "lookahead", "any", "multi", "mixed"]].sum())
    print(
        d.groupby(["group", "layout"])[["separate", "common", "delta"]].mean().groupby(level=0).mean()
    )
    pd.DataFrame(choices).to_csv(root / "chosen.csv", index=False)


def resample(x):
    a = x.groupby("layout").mean().values
    rng = np.random.default_rng(312)
    return np.round(
        np.percentile(a[rng.integers(len(a), size=(20000, len(a)))].mean(1), [2.5, 97.5]) * 100, 2
    )


def main():
    test = metrics("test")
    assert len(test) == 256 and test.groupby(["rule", "method"]).id.nunique().eq(64).all()
    print(
        "sides",
        test.groupby(["rule", "method", "side"])[
            [
                "returned",
                "pre",
                "reached",
                "closed",
                "lift",
                "held",
                "transport",
                "success",
                "protection",
            ]
        ]
        .sum()
        .to_string(),
    )
    print("failure", test.groupby(["rule", "method", "stage", "reason"]).size())
    print(
        "wrist",
        test.groupby("method")[
            ["q5_neg", "q5_out", "q5_switch_out", "q5_sw_n", "q5_sw_neg", "q5_sw_bad"]
        ].sum(),
    )
    print("wrist starts", test.q5_start.agg(["min", "max"]))
    print(
        "success motion",
        test[test.success]
        .groupby("method")[
            ["hold_min", "slip", "tail_xy", "max_force", "max_speed", "tail_dx", "lift_wobble"]
        ]
        .median(),
    )
    test["name"] = test.rule + "-" + test.method
    rows = []
    for old, new in [
        ("S1-IK", "C8-IK"),
        ("S1-PPO", "C8-PPO"),
        ("S1-PPO", "S1-IK"),
        ("C8-PPO", "C8-IK"),
    ]:
        a, b = [test[test.name == key].set_index("id").sort_index() for key in (old, new)]
        both = a.reached & b.reached
        gain = b.success & ~a.success
        harm = a.success & ~b.success
        diff = gain.astype(int) - harm.astype(int)
        ci = resample(pd.DataFrame(dict(layout=a.layout, diff=diff)))
        rows.append(
            dict(
                old=old,
                new=new,
                gain=gain.sum(),
                harm=harm.sum(),
                net=diff.sum(),
                low=ci[0],
                high=ci[1],
                gain_via_entry=(gain & ~a.reached).sum(),
                joint_reached=both.sum(),
                before=a.success[both].sum(),
                after=b.success[both].sum(),
                gain_both=(gain & both).sum(),
                harm_both=(harm & both).sum(),
                changed=(a.j != b.j).sum(),
            )
        )
    pair = pd.DataFrame(rows)
    print(pair.to_string(index=False))
    pair.to_csv(root / "pairs.csv", index=False)
    print(pd.read_csv(root / "test_est.csv").iloc[1:][["latency", "vision"]].quantile([0.5, 0.95]))
    print(test.groupby("rule").select_ms.quantile([0.5, 0.95]))
    print("timing", np.load(root / "test.npz")["timing"])


def confirm():
    d = metrics("confirm")
    q = pd.read_csv(root / "chosen.csv")
    a = d.merge(q, on=["id", "group", "j"])
    a["directional"] = np.where(a.dir == 1, a.plus, a.minus)
    for g, b in a.groupby("group"):
        orig = pd.read_csv(root / f"{g}32_results.csv")
        c = b.merge(orig, on=["id", "dir", "j"], suffixes=("", "_prev"))
        print(
            g,
            "common",
            b[b.common].success.sum(),
            "separate",
            b[b.directional].success.sum(),
            "both",
            b[b.directional].shape[0],
        )
        print(pd.crosstab(c.success_prev, c.success))
        print(
            "repeated differences",
            sum(
                (
                    v.success.nunique() > 1
                    and v.reached.all()
                    and v.success_prev.nunique() > 1
                    and v.reached_prev.all()
                    and v.success.eq(v.success_prev).all()
                )
                for _, v in c.groupby(["id", "dir"])
            ),
        )
    a.to_csv(root / "replications.csv", index=False)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
