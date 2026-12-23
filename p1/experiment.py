from .cap_arm import *
from .demo import prepare
from .guard import Guard
from core import local, compose, apply, mat, error
from collections import Counter
import csv
import pandas as pd
from pathlib import Path

CONFIG = dict(
    pre=107,
    down=45,
    retreat=45,
    dwell=5,
    mm=10,
    deg=2,
    k_mm=10,
    settle=0.10,
    clear=0.005,
    max_speed=1.16,
    limit_excess=0.001,
    finger=0.06,
    seed=100231,
    offset=0.030,
    air=0.022,
)


def make_plan(
    ctrl,
    key,
    ids,
    n=8,
    dx=0,
    dyaw=0,
    none=False,
    select="all",
    path="direct",
    selector=None,
    initial=None,
):
    z = np.load(out / "truth.npz")
    rows = []
    for index in ids:
        s = int(z["side"][index])
        k = int(z["kind"][index])
        c = z["centers"][index].copy()
        c[k, 0] += dx * 0.001 * (1 - 2 * s)
        yaw = z["yaw"][index] + dyaw * (1 - 2 * s)
        pref = None if none else quat(orientation(yaw))[0]
        q_start = z["q"][index] if initial is None else initial[index]
        v = View(1, s, q_start.copy(), np.zeros(6), c, k)
        arm = Arm(v, ctrl, n=n, selector=selector)
        request = prepare(arm, c[k], pref)
        if not len(request.paths):
            raise ValueError(request.reason)
        r = request
        for j in range(n):
            if select != "all" and j != r.selected and not (j == 0 and r.selected < 0):
                continue
            a = r.paths[j].copy()
            if path == "above":
                mid = a[0].copy()
                mid[2] += 0.09
                a = np.vstack([mid, a])
            if path == "micro":
                micro = a[0].copy()
                micro[0] += 0.004 * (1 - 2 * s)
                a = np.vstack((a[0], micro, a[0]))
            row = dict(
                id=int(index),
                side=s,
                layout=int(z["layout"][index]),
                split=str(z["split"][index]),
                start=int(z["start"][index]),
                kind=k,
                proposal=j,
                offset=r.offsets[j],
                allowed=bool(r.valid[j]),
                reason=str(r.reason[j]),
                A=0,
                B=r.geometric,
                pick=r.selected,
                gap=r.clearance[j],
                gen_ms=r.timing[0],
                filter_ms=r.timing[1],
                rank_ms=r.timing[2],
                one_ms=r.timing[3],
                mode=path,
                no_pref=none,
                projection=r.projection,
                theta=yaw if not none else None,
                ctrl="P0-3400",
                shape="neutral-01",
                frame=v.frame,
                horizon=107,
                probe=45,
            )
            for field, value in zip(
                "cost residual ik_gap margin travel adjust sv saturation lead cmd_dp cmd_dr".split(),
                [*r.evidence[j], *r.aux[j]],
            ):
                row[field] = value
            for label, arr in [
                ("q", v.q),
                ("dq", v.dq),
                ("zerr", v.q * 0),
                ("last", v.q * 0),
                ("ik", r.ik[j]),
                ("pref", pref if pref is not None else np.zeros(4)),
                ("obs", c.flatten()),
                ("goal", a.flatten()),
            ]:
                row.update({label + str(l): x for l, x in enumerate(arr)})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / (key + "_plan.csv"), index=False)
    print(
        "LOCKED",
        key,
        len(df),
        df.allowed.sum(),
        "before rollout",
        hashlib.sha256((out / (key + "_plan.csv")).read_bytes()).hexdigest(),
    )
    return df


def cols(df, prefix, n):
    return df[[prefix + str(i) for i in range(n)]].values


def host(lab, df, key, chunk, keep=False, servo=None, moving=False):
    n0 = len(df)
    df = df.iloc[np.arange(lab.n) % n0]
    s = df.side.values
    q0 = cols(df, "q", 6)
    observed = cols(df, "obs", 15).reshape(-1, 5, 3)
    truth = np.load(out / "truth.npz")["centers"][df.id.values]
    mode = df["mode"].iloc[0]
    stages = 4 if mode == "above" else 3
    paths = cols(df, "goal", 7 * stages).reshape(-1, stages, 7)
    k = df.kind.values
    if not moving:
        lab.reset(s, q0, truth)
    else:
        assert np.allclose(lab.q.cpu().numpy(), q0, atol=1e-6)
        assert np.allclose(lab.dq.cpu().numpy(), cols(df, "dq", 6), atol=1e-6)
    g = Guard(lab, observed)
    T = lab.tensor
    m = lab.mem
    goals = T(paths)
    # Measured robot feedback only. Never use the diagnostic target to make a decision.
    if servo is not None:
        # Native joint trajectory computed from four-seed, continuation IK on same goals.
        q_pre = cols(df, "ik", 6)
        joints = [q_pre]
        for gi in [1, 2]:
            joints.append(solve(joints[-1], s, paths[:, gi, :3], rotation(paths[:, gi, 3:]), 18))
        ref = T(np.stack(joints, 1))
        misses = torch.zeros(lab.n, dtype=torch.bool, device="cuda")
        for gi in range(3):
            gap = error(compose(lab.base, m.fk(ref[:, gi])), goals[:, gi])
            misses |= (gap[:, 0] > 0.003) | (gap[:, 1] > math.radians(1.0))
    pre = stages - 3
    ix = lab.rows
    d = T(D)[lab.s]
    alive = torch.ones_like(ix, dtype=torch.bool)
    active = ix < n0
    if moving:
        active &= torch.as_tensor(df.allowed.values, device=ix.device)
    phase = torch.zeros_like(ix)
    age = phase.clone()
    streak = phase.clone()
    stop = phase.clone()
    completed = torch.zeros((lab.n, stages), device="cuda", dtype=torch.long)
    began = completed.clone()
    first = completed.clone()
    switch = torch.zeros_like(completed, dtype=torch.float32)
    jump = switch.clone()
    velocity = switch.clone()
    captured = switch.clone()
    budget = torch.tensor(([55, 107, 45, 45] if pre else [107, 45, 45]), device="cuda")

    def start(idx, step):
        if not len(idx):
            return
        w = goals[idx, phase[idx]]
        cur = m.fk(lab.q)[idx]
        old = m.z[idx].clone()
        if step:
            switch[idx, phase[idx]] = abs(old - lab.q[idx]).amax(1)
            velocity[idx, phase[idx]] = abs(lab.dq[idx]).amax(1)
        m.reset_rows(idx, lab.q[idx], local(lab.base[idx], w), cur)
        if keep and step:
            m.z[idx] = old
        age[idx] = 0
        streak[idx] = 0
        began[idx, phase[idx]] = step + 1

    start(ix, 0)
    if servo is not None:
        stop[misses] = 4
        active &= ~misses
    trace = []
    last = lab.q.clone()
    firstcmd = 0
    t0 = now()
    # 107 ticks total for approach, including a possible waypoint.
    for tick in range(1, 198):
        j = now()
        fkpose = m.fk(lab.q)
        obs = m.encode(lab.q, lab.dq, fkpose)
        prior = lab.q
        before = lab.dq
        old_z = m.z.clone()
        if servo is None:
            a = lab.ctrl.act(obs)
            z = m.integrate(a)
        else:
            # Common path speed, joint feedback, active-side absolute position and slew limits.
            speed, kp, kd = servo
            remaining = ref[ix, phase] - old_z
            inc = remaining / torch.maximum(
                torch.ones_like(age[:, None]), remaining.abs().amax(1, True) / (0.05 * speed)
            )
            step = inc + kp * (lab.q - old_z) - kd * lab.dq
            z = (old_z + step.clamp(-0.05, 0.05)).clamp(lab.limits[:, :, 0], lab.limits[:, :, 1])
            a = (z - old_z) / 0.05
            m.z = z
            m.last = a.clone()
        gaps = g.check(prior)
        predicted = g.check(prior + (z - prior).clamp(-0.05, 0.05))
        danger = torch.minimum(gaps, predicted).amin(1) < CONFIG["clear"]
        bad = ~torch.isfinite(z).all(1) | (lab.dq.abs().amax(1) > CONFIG["max_speed"])
        block = active & (danger | bad)
        stop[block] = torch.where(danger[block], 1, 2)
        active = active & ~block
        new = active & (age == 0)
        jump[ix[new], phase[new]] = abs(z[new] - last[new]).amax(1)
        cmd = torch.where(active[:, None], z, prior)
        last = cmd
        decision = (now() - j) * 1000
        if tick == 1:
            firstcmd = decision
        lab.tick(cmd)
        post = m.fk(lab.q)
        m.advance(post)
        measured = lab.link()
        pose = compose(lab.base, post)
        wp = pose[:, :3] + apply(mat(pose[:, 3:]), d)
        goal = goals[ix, phase]
        wk = goal[:, :3] + apply(mat(goal[:, 3:]), d)
        err = error(pose, goal)
        kw = (wp - wk).norm(dim=1)
        subgap = torch.stack([g.check(lab.sub[:, u]) for u in range(3)], 1).amin(1)
        violation = (
            (lab.excess > 0.001)
            | (lab.peak.amax(1) > 1.16)
            | (lab.drift[:, 0] > 0.06)
            | (lab.drift[:, 1] > 0.005)
            | ~torch.isfinite(lab.q).all(1)
        )
        stop[active & violation] = 2
        stop[active & (subgap.amin(1) < 0.005)] = 1
        act = active.clone()
        active = active & (stop == 0)
        age += active.long()
        precise = (mode == "micro") & (phase > 0)
        hit = (err[:, 0] <= torch.where(precise, 0.001, 0.01)) & (
            err[:, 1] <= torch.where(precise, math.radians(0.25), math.radians(2))
        )
        hit = hit & (kw <= torch.where(precise, 0.001, 0.01))
        first[
            ix[active & hit & (first[ix, phase] == 0)], phase[active & hit & (first[ix, phase] == 0)]
        ] = tick
        steady = hit & (lab.dq.abs().amax(1) <= 0.10)
        streak = torch.where(active & steady, streak + 1, 0)
        success = active & (streak >= 5)
        completed[ix[success], phase[success]] = tick
        captured[ix[success], phase[success]] = wp[success, 2]
        timeout = active & ~success & ((age >= budget[phase]) | ((phase <= pre) & (tick >= 107)))
        stop[timeout] = 3
        active = active & ~timeout
        # All active rows log their own controls and transition before a partial reset.
        trace.append(
            torch.cat(
                (
                    prior,
                    before,
                    old_z,
                    obs[:, 44:],
                    cmd,
                    lab.q,
                    lab.dq,
                    measured,
                    pose,
                    err,
                    kw[:, None],
                    phase[:, None],
                    act[:, None],
                    stop[:, None],
                    lab.peak,
                    lab.excess[:, None],
                    lab.drift,
                    subgap,
                    wp,
                    lab.sub.flatten(1),
                    a,
                    torch.full_like(kw[:, None], decision),
                ),
                1,
            )
        )
        final = success & (phase == stages - 1)
        active = active & ~final
        switchers = torch.where(success & ~final)[0]
        phase[switchers] += 1
        start(switchers, tick)
        # Invalidate terminated rows; subsequent padding is explicitly inactive.
        m.z[~active] = lab.q[~active]
        m.last[~active] = 0
        if not active.any():
            break
    # Explicit handover to damping around measured joint positions.
    for _ in range(5):
        lab.tick(lab.q)
    elapsed = now() - t0
    y = torch.stack(trace, 1)[:n0].cpu().numpy()
    done = completed[:n0].cpu().numpy()
    timing = first[:n0].cpu().numpy()
    arr = lambda x: x[:n0].cpu().numpy()
    xyz = arr(captured)
    reasons = arr(stop)
    begin = arr(began)
    zerr = arr(switch)
    cmdjump = arr(jump)
    vel = arr(velocity)
    outpath = out / f"{key}_{chunk}.npz"
    np.savez(
        outpath,
        traj=y,
        phase_start=begin,
        completed=done,
        entered=timing,
        switch=zerr,
        jump=cmdjump,
        vel=vel,
        candidate=df.proposal.values[:n0],
        ids=df.id.values[:n0],
        goals=paths[:n0],
        q0=q0[:n0],
    )
    # Isolated diagnosis. Correct the intended K center by the unknown prompt offset.
    bias = observed[np.arange(len(k)), k] - truth[np.arange(len(k)), k]
    records = []
    for l in range(n0):
        i = df.iloc[l]
        if moving and not i.allowed:
            continue
        tr = y[l]
        # 0 q 6 dq 12 z 18 last 24 cmd 30 q' 36 dq' 42 link 49 FK 56 e 58 k
        # 59 phase 60 executed 61 stop 62 peak 68 excess 69 drift 71 gaps 76 K 79 subq 97 a 103 ms
        steps = tr[:, 60] > 0
        total = int(steps.sum())
        real = tr[steps]
        physical = True
        objerr = []
        for u, t in enumerate(done[l]):
            if not t:
                continue
            target = paths[l, u, :3] + rotation(paths[l, u, 3:]) @ D[s[l]] - bias[l]
            mx = norm(tr[t - 5 : t, 76:79] - target).max()
            objerr.append(mx)
            physical = physical and mx <= 0.010
        depth = (xyz[l, pre] - xyz[l, pre + 1]) if done[l, pre + 1] else np.nan
        complete = bool(done[l, -1] and physical and (mode == "micro" or 0.025 <= depth <= 0.035))
        records.append(
            dict(
                id=i.id,
                proposal=i.proposal,
                trace=outpath.name,
                row=l,
                approach=bool(timing[l, pre]),
                hold=bool(done[l, pre]),
                down=bool(done[l, pre + 1]),
                retreat=bool(done[l, -1]),
                success=complete,
                physical=physical if objerr else None,
                first_s=timing[l, pre] / 20 or None,
                stable_s=done[l, pre] / 20 or None,
                down_s=done[l, pre + 1] / 20 or None,
                retreat_s=done[l, -1] / 20 or None,
                depth_mm=depth * 1000,
                steps=total,
                reason=[
                    "complete" if complete else "object_or_depth",
                    "geometry_guard",
                    "joint_guard",
                    "timeout",
                    "ik_unresolved",
                ][reasons[l]],
                status_code=reasons[l],
                last_phase=int(tr[max(0, total - 1), 59]),
                jump=cmdjump[l, 1:].max(),
                zerr=zerr[l, 1:].max(),
                switch_speed=vel[l, 1:].max(),
                peak=real[:, 62:68].max() if total else None,
                excess=real[:, 68].max() if total else None,
                finger=real[:, 69].max() if total else None,
                passive=real[:, 70].max() if total else None,
                min_gap=real[:, 71:76].min() if total else None,
                first_cmd_ms=firstcmd,
                batch_wall_s=elapsed,
                end_mm=1000 * real[-1, 56] if total else None,
                end_deg=np.rad2deg(real[-1, 57]) if total else None,
                branch_delta=norm(
                    tr[done[l, pre] - 1, 30:36]
                    - i[["ik" + str(u) for u in range(6)]].to_numpy(dtype=float)
                )
                if done[l, pre]
                else None,
            )
        )
    np.savez(
        out / f"{key}_{chunk}_diagnostic.npz",
        true_center=truth[:n0],
        bias=bias[:n0],
        object_errors=np.array([norm(v) for v in bias[:n0]]),
    )
    print(key, chunk, n0, round(elapsed, 2), Counter(r["reason"] for r in records))
    return records


def evaluate(lab, key, plan, keep=False):
    actual = plan[plan.allowed]
    results = []
    for start in range(0, len(actual), lab.n):
        results += host(lab, actual.iloc[start : start + lab.n], key, start // lab.n, keep)
        pd.DataFrame(results).to_csv(out / (key + "_actual.csv"), index=False)
    print("DONE", key, len(results))


def run(lab, name):
    if name == "dev":
        p = make_plan(lab.ctrl, name, range(32))
        evaluate(lab, name, p)
        lab.inspect()
    elif name == "main":
        cfg = dict(
            CONFIG,
            model=hashlib.sha256(Path("artifacts/best.pt").read_bytes()).hexdigest(),
            split=hashlib.sha256((out / "truth.npz").read_bytes()).hexdigest(),
            dev32=list(range(8)),
            train=list(range(8, 56)),
            val=list(range(56, 72)),
            holdout=list(range(72, 88)),
            angles=angles(8).tolist(),
            calibration=hashlib.sha256((out / "calibration.json").read_bytes()).hexdigest(),
        )
        (out / "lock.json").write_text(json.dumps(cfg, indent=2))
        p = make_plan(lab.ctrl, name, range(32, 288))
        evaluate(lab, name, p)
        lab.inspect()
    elif name == "extras":
        dev = pd.read_csv(out / "dev_plan.csv")
        evaluate(lab, "repeat", dev)
        ext = make_plan(lab.ctrl, "c32", range(32), 32)
        assert np.allclose(cols(ext[ext.proposal < 8], "goal", 21), cols(dev, "goal", 21))
        evaluate(lab, "c32", ext[ext.proposal >= 8])
        evaluate(lab, "keep", dev, True)
        for key, opt in [
            ("above", dict(path="above")),
            ("micro", dict(path="micro")),
            ("nopref", dict(none=True)),
            ("x5", dict(dx=5)),
            ("x15", dict(dx=15)),
            ("x30", dict(dx=30)),
            ("yaw15", dict(dyaw=15)),
            ("yaw45", dict(dyaw=45)),
            ("both", dict(dx=15, dyaw=45)),
        ]:
            p = make_plan(lab.ctrl, key, range(32), **opt)
            evaluate(lab, key, p)
    elif name == "holdout":
        assert not (out / "holdout_plan.csv").exists()
        decision = json.loads((out / "decision.json").read_text())
        assert decision["rule"] == "B" and decision["families"] == list(range(72, 88))
        lock = json.loads((out / "lock.json").read_text())
        assert lock["split"] == hashlib.sha256((out / "truth.npz").read_bytes()).hexdigest()
        assert lock["calibration"] == hashlib.sha256((out / "calibration.json").read_bytes()).hexdigest()
        assert all(lock[k] == v for k, v in CONFIG.items())
        p = make_plan(lab.ctrl, "holdout", range(288, 352))
        selected = p[p.allowed & (p.proposal == p.B)]
        print("Holdout single decisions", len(selected), "rejected", 64 - len(selected))
        evaluate(lab, "holdout", selected)
        evaluate(lab, "reference", p[(p.proposal == 0) & p.allowed])
    elif name == "moving":
        from .controls import moving

        moving(lab)
    elif name == "controls":
        from .controls import controls

        controls(lab)
    elif name == "alt":
        from .controls import alternative

        alternative(lab)
    elif name == "agreement":
        from .agreement import agreement

        agreement(lab)
    elif name == "demo":
        from .live import demo

        demo(lab)
    else:
        raise ValueError(name)
