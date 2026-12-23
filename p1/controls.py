"""Supplementary experiments. Held-out layouts never enter tuning or controls."""

from .experiment import *


def controls(lab):
    assert lab.n == 256
    p = pd.read_csv(out / "dev_plan.csv")
    sets = [(0.68, 0.15, 0.002), (0.9, 0.1, 0.001), (1.0, 0.05, 0.0005)]
    scores = []
    for j, servo in enumerate(sets):
        key = "ikdev" + str(j)
        r = host(lab, p[p.allowed], key, 0, servo=servo)
        a = pd.DataFrame(r)
        a.to_csv(out / (key + "_actual.csv"), index=False)
        scores.append((int(a.success.sum()), -float(a.retreat_s.median()), -j))
    idx = -max(scores)[2]
    (out / "traditional.json").write_text(json.dumps(dict(settings=sets, dev=scores, chosen=idx)))
    val = pd.read_csv(out / "main_plan.csv")
    val = val[(val.split == "validation") & val.allowed]
    result = []
    for chunk, start in enumerate(range(0, len(val), lab.n)):
        result.extend(host(lab, val.iloc[start : start + lab.n], "ikval", chunk, servo=sets[idx]))
    pd.DataFrame(result).to_csv(out / "ikval_actual.csv", index=False)
    moving(lab)


def moving(lab):
    assert lab.n == 256
    p = pd.read_csv(out / "dev_plan.csv")
    # Each copy sees the same measured prefix within an initial-state group.
    z = np.load(out / "truth.npz")
    ids = np.repeat(np.arange(32), 8)
    s = z["side"][ids]
    scene = z["centers"][ids]
    q = z["q"][ids]
    lab.reset(s, q, scene)
    g = Guard(lab, scene)
    prefix = []
    initial = lab.tensor(q)
    for i in range(1, 5):
        delta = lab.tensor(np.array([0.009, 0.0, 0.0, 0.0, 0.0, 0.012])) * (1 - 2 * lab.s[:, None])
        zcmd = initial + delta * i
        assert (g.check(zcmd) > 0.005).all()
        lab.tick(zcmd)
        assert all((g.check(lab.sub[:, u]) > 0.005).all() for u in range(3))
        prefix.append(torch.cat([lab.q, lab.dq, zcmd], 1))
    np.save(out / "moving_prefix.npy", torch.stack(prefix, 1).cpu().numpy())
    allq = lab.q.cpu().numpy()
    alldq = lab.dq.cpu().numpy()
    print("moving v", np.percentile(abs(alldq).max(1), [0, 50, 100]))
    assert np.max(abs(allq - allq[::8].repeat(8, 0))) < 1e-5
    new = p.copy()
    for i in range(32):
        mask = new.id == i
        kd = int(z["kind"][i])
        v = View(5, int(s[i * 8]), allq[8 * i], alldq[8 * i], scene[i * 8], kd)
        r = prepare(Arm(v, lab.ctrl), v.centers[kd], quat(orientation(z["yaw"][i]))[0])
        new.loc[mask, "B"] = r.selected
        new.loc[mask, "pick"] = r.selected
        new.loc[mask, "frame"] = 5
        for k, val in zip(
            "cost residual ik_gap margin travel adjust sv saturation lead cmd_dp cmd_dr".split(),
            np.column_stack((r.evidence, r.aux)).T,
        ):
            new.loc[mask, k] = val
        for k, val in zip(["gen_ms", "filter_ms", "rank_ms", "one_ms"], r.timing):
            new.loc[mask, k] = val
        for j in range(6):
            new.loc[mask, "ik" + str(j)] = r.ik[:, j]
    for j in range(6):
        new["q" + str(j)] = allq[:, j]
        new["dq" + str(j)] = alldq[:, j]
    new.to_csv(out / "moving_plan.csv", index=False)
    # Keep identical clone offsets and the same simulation state, including drive caches.
    # Ineligible rows enter braking before any P0 command and receive no outcome label.
    result = host(lab, new, "moving", 0, moving=True)
    pd.DataFrame(result).to_csv(out / "moving_actual.csv", index=False)
    print("CONTROLS DONE")


def alternative(lab):
    # Choose one distinct initial configuration by static clearance alone on dev.
    z = np.load(out / "truth.npz")
    q = z["q"][:32]
    s = z["side"][:32]
    frames = fk(q, s)[:, 7]
    candidates = []
    for elbow, wrist in [(True, 0), (False, 1), (False, -1), (True, 1), (True, -1)]:
        seed = q.copy()
        if elbow:
            seed[:, 1] += q[:, 2]
            seed[:, 3] += q[:, 2]
            seed[:, 2] *= -1
        if wrist:
            seed[:, 3] += wrist * np.pi * (1 - 2 * s)
            seed[:, 4] *= -1
            seed[:, 5] -= wrist * np.pi * (1 - 2 * s)
        sol = solve(seed, s, frames[:, :3, 3], frames[:, :3, :3], 48)
        candidates.append(sol)
    sol = np.vstack(candidates)
    n = len(sol)
    side = np.tile(s, len(candidates))
    proxy = SimpleNamespace(s=torch.tensor(side, device="cuda"), n=n, tensor=lab.tensor)
    g = Guard(proxy, np.tile(z["centers"][:32], (len(candidates), 1, 1)))
    gap = g.check(lab.tensor(sol)).amin(1).cpu().numpy()
    err = abs(fk(sol, side)[:, 7] - np.tile(frames, (len(candidates), 1, 1))).max((1, 2))
    distinct = (sol[:, [2, 4]] * np.tile(q[:, [2, 4]], (len(candidates), 1)) < 0).any(1)
    allowed = (err < 1e-5) & (gap > 0.008) & distinct
    best = np.where(allowed, gap, -np.inf).reshape(-1, 32).argmax(0) * 32 + np.arange(32)
    ids = np.flatnonzero(allowed[best])
    np.savez(out / "alt_init.npz", q=sol, gap=gap, err=err, allowed=allowed, selected=best, used=ids)
    print("matched dev", ids, "max fk residual", err[best[ids]].max())
    p = make_plan(lab.ctrl, "alt", ids, initial=sol[best])
    evaluate(lab, "alt", p)
