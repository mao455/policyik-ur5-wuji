from .scene import Lab
from .service import *
from .safety import Safety, REASONS
from . import root
import pandas as pd
from core import local, compose, apply, mat, error


def col(df, k, n):
    return df[[k + str(j) for j in range(n)]].values


def plan(mode):
    runkey = mode
    mode = mode.removesuffix("32")
    ctrl = Controller(device="cuda:0")
    split = "test" if mode == "test" else "dev"
    df = pd.read_csv(root / "requests.csv").merge(pd.read_csv(root / f"{split}_est.csv"))
    if mode == "test":
        from .freeze import check

        check()
    if mode == "test":
        assert (root / "lock.json").exists() and not (root / "test_plan.csv").exists()
    if mode.startswith("pilot"):
        df = df.iloc[:8]
    if mode == "demo":
        df = df.iloc[:1]
    rows = []
    branch = mode in ("yaw", "local", "stress", "stress2", "confirm")
    if mode == "confirm":
        choices = pd.read_csv(root / "chosen.csv")
    groups = ["yaw", "local"] if mode.startswith("stress") else ["local" if mode == "local" else "yaw"]
    if mode == "confirm":
        groups = ["yaw", "local"]
    for a in df.itertuples():
        s = a.side
        q = np.array([getattr(a, "q" + str(i)) for i in range(6)])
        if mode.startswith("stress") or mode == "confirm":
            q += (
                (-1 if mode == "stress2" else 1)
                * np.array([0.002, -0.003, 0.002, 0.001, 0.002, -0.003])
                * (1 - 2 * s)
            )
        p = np.array([a.b0, a.b1, a.b2])
        if mode == "mono":
            p = np.array([a.a0, a.a1, a.a2])
        pref = quat(orientation(a.yaw))[0]
        for direction in [1, -1] if branch else [1]:
            d = np.array([a.dx, a.dy, 0.0]) * direction
            for group in groups:
                for rule in (
                    ["all"]
                    if branch
                    else (["C8"] if mode in ("demo", "mono", "multiview") else ["S1", "C8"])
                ):
                    v = View(1, s, q, np.zeros(6), scene(p[None])[0], 3)
                    arm = ShiftArm(v, ctrl, single=rule == "S1")
                    t0 = now()
                    req = arm.pick_and_shift(
                        position_hint_W=p,
                        orientation_hint_W=pref,
                        intent="sphere_top",
                        displacement_W=d,
                    )
                    ms = (now() - t0) * 1000
                    failed = req.selected < 0
                    if not failed:
                        if mode == "confirm" and group == "local":
                            req.selected = int(
                                choices[(choices.id == a.id) & (choices.group == group)].angle_id.iloc[
                                    0
                                ]
                            )
                        idx, k, paths = candidates(req, group)
                        future = lookahead(req, idx, paths) if branch else np.zeros((8, 4))
                    js = range(8) if branch else [max(0, req.selected)]
                    if mode == "confirm":
                        js = choices[(choices.id == a.id) & (choices.group == group)].j.values
                    for j in js:
                        reject = (
                            (1 if not np.isfinite(p).all() else 2)
                            if failed
                            else 0
                            if req.valid[idx[j]]
                            else 2
                        )
                        y = 0 if failed else idx[j]
                        base = dict(
                            id=a.id,
                            layout=a.layout,
                            side=s,
                            group=group,
                            rule=rule,
                            dir=direction,
                            j=j,
                            angle_id=y,
                            dx=d[0],
                            dy=d[1],
                            yaw=a.yaw,
                            select_ms=ms,
                            vision_ms=a.latency,
                            info=a.info,
                            reject=reject,
                            pick=-1 if failed else req.selected,
                            hand="opp134",
                            history="z=q; action=0",
                            split=split,
                        )
                        for key, vec in [
                            ("q", q),
                            ("dq", np.zeros(6)),
                            ("p", p),
                            ("pref", pref),
                            ("ik", q if failed else req.ik[y]),
                            ("path", np.zeros(28) if failed else paths[j].ravel()),
                            ("k", np.zeros(3) if failed else k[j]),
                            ("geom", np.zeros(7) if failed else req.evidence[y]),
                            ("transition", np.zeros(5) if failed else req.transition[y]),
                            ("future", np.zeros(4) if failed else future[j]),
                        ]:
                            base.update({key + str(i): value for i, value in enumerate(vec)})
                        for method in (
                            ["PPO"]
                            if branch or mode in ("mono", "demo", "multiview")
                            else ["IK", "PPO"]
                        ):
                            rows.append(dict(base, method=method))
    f = pd.DataFrame(rows)
    f.to_csv(root / f"{runkey}_plan.csv", index=False)
    print("plan", mode, len(f), f.reject.value_counts())
    return f


def rollout(lab, df, mode):
    t0 = now()
    s = df.side.values
    q0 = col(df, "q", 6)
    constructors = pd.read_csv(root / "constructor.csv").set_index("id")
    c = constructors.loc[df.id, ["x", "y", "z"]].values
    lab.initial(s, q0, c)
    if abs(lab.q - lab.tensor(q0)).max() > 0.001 or lab.dq.abs().max() > 0.01:
        raise RuntimeError("stale start")
    T = lab.tensor
    m = lab.mem
    guard = Safety(lab, np.nan_to_num(col(df, "p", 3), nan=9))
    paths = col(df, "path", 28).reshape(-1, 4, 7).copy()
    paths[df.reject.values > 0, :, 3] = 1.0
    goals = T(paths)
    hand = T(handprogram(s))
    ref = col(df, "ik", 6)
    servo = torch.tensor((df.method == "IK").values, device="cuda")[:, None]
    stop = torch.tensor(df.reject.values.copy(), device="cuda")
    streak = stop * 0
    ctrl = []
    t1 = now()
    offset = T(col(df, "k", 3))
    for tick, (stage, i, w) in enumerate(schedule()):
        k = stage // 2
        target = goals[:, k] if stage % 2 or not stage else goals[:, k - 1] * (1 - w) + goals[:, k] * w
        if stage in (2, 4, 6) and (i == 0 or w < 1 or oldw < 1):
            ref = solve(ref, s, target[:, :3].cpu().numpy().astype(float), rotation(paths[:, 0, 3:]), 7)
        oldw = w
        before = lab.q
        p = m.fk(before)
        if i == 0 and stage in (0, 2, 4, 6):
            m.reset_rows(slice(None), before, local(lab.base, target), p)
        elif stage in (2, 4, 6):
            m.goal = local(lab.base, target)
            m.record(p)
        old = m.z.clone()
        obs = m.encode(before, lab.dq, p)
        z = m.integrate(lab.ctrl.act(obs))
        rem = T(ref) - old
        inc = rem / (rem.abs().amax(1, True) / 0.05).clamp_min(1)
        fb = (inc + 0.05 * (before - old) - 0.0005 * lab.dq).clamp(-0.05, 0.05)
        z = torch.where(servo, (old + fb).clamp(lab.limits[:, :, 0], lab.limits[:, :, 1]), z)
        m.z = z
        m.last = torch.where(servo, fb / 0.05, m.last)
        handcmd = hand[:, 0] if stage == 0 else hand[:, 1] if stage == 2 else hand[:, 2]
        if stage in (1, 3):
            j = stage // 2
            handcmd = (1 - w) * hand[:, j] + w * hand[:, j + 1]
        allowed = stage >= 2
        gaps = guard.gap(before, lab.h, allowed)
        pred = guard.gap(before + (z - before).clamp(-0.05, 0.05), handcmd, allowed)
        bad = torch.minimum(gaps, pred).amin(1) < 0.005
        stop[(stop == 0) & bad] = 5
        invalid = (
            ~z.isfinite().all(1)
            | (lab.dq.abs().amax(1) > 1.16)
            | ((handcmd > guard.lim[:, :, 1]) | (handcmd < guard.lim[:, :, 0])).any(1)
        )
        stop[(stop == 0) & invalid] = 8
        active = stop == 0
        cmd = torch.where(active[:, None], z, before)
        h = torch.where(active[:, None], handcmd, lab.h)
        lab.tick(cmd, h)
        flags = guard.post(stage, h)
        stop[active] = flags[active]
        actual = torch.stack(
            [guard.gap(row[:, :6], row[:, 12:32], allowed) for row in lab.last.unbind(1)]
        ).amin(0)
        stop[(stop == 0) & (actual.amin(1) < 0.005)] = 6
        m.advance(m.fk(lab.q))
        pose = compose(lab.base, m.fk(lab.q))
        err = error(pose, target)

        ke = (pose[:, :3] - target[:, :3] + apply(mat(pose[:, 3:]) - mat(target[:, 3:]), offset)).norm(
            dim=1
        )
        ok = (
            (err[:, 0] <= 0.01)
            & (err[:, 1] <= np.deg2rad(2))
            & (ke <= 0.01)
            & (lab.dq.abs().amax(1) <= 0.10)
        )
        streak = torch.where(ok, streak + 1, 0)
        if stage in (0, 2) and i + 1 == TICKS[stage]:
            stop[(stop == 0) & (streak < 5)] = 3 + stage // 2
        ctrl.append(
            torch.cat(
                [
                    old,
                    obs[:, 44:],
                    cmd,
                    h,
                    target,
                    gaps,
                    pred,
                    actual,
                    err,
                    ke[:, None],
                    active[:, None],
                    stop[:, None],
                    z,
                ],
                1,
            )
        )
        if i + 1 == TICKS[stage]:
            print(
                STAGES[stage],
                (stop == 0).sum().item(),
                np.bincount(stop.cpu().numpy()),
                round(now() - t1, 2),
            )
    raw = torch.cat(lab.raw, 1).cpu().numpy()
    u = torch.stack(ctrl, 1).cpu().numpy()
    t2 = now()
    np.savez(
        root / f"{mode}.npz",
        traj=raw,
        control=u,
        fingers=guard.touch.cpu().numpy(),
        start=lab.settled.cpu().numpy(),
        timing=[t1 - t0, t2 - t1],
    )
    print("time", t1 - t0, t2 - t1)
    print("final lift", np.round((raw[:20, -1, 61] - raw[:20, 44, 61]) * 1e3, 2))
    print("stops", [(REASONS[j], int(n)) for j, n in enumerate(np.bincount(stop.cpu().numpy())) if n])


def execute(mode):
    f = plan(mode)
    # At most 32 clones. Match clone origins across direction and executor.
    f = f.sort_values(
        ["method", "rule", "group", "dir", "id", "j"],
        ascending=[True, True, True, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    f.to_csv(root / f"{mode}_plan.csv", index=False)
    n = min(32, len(f))
    assert len(f) % n == 0
    lab = Lab(n)
    if n == len(f):
        return rollout(lab, f, mode)
    paths = []
    for i in range(0, len(f), n):
        key = mode + "_" + str(i)
        paths.append(root / f"{key}.npz")
        rollout(lab, f.iloc[i : i + n], key)
        print("batch", mode, i + n, len(f))
    parts = [np.load(p) for p in paths]
    np.savez(root / f"{mode}.npz", **{k: np.concatenate([a[k] for a in parts]) for k in parts[0].files})
    for a, p in zip(parts, paths):
        a.close()
        p.unlink()
