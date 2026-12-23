"""The host owns time, safety and all joint writes. This run never requests a probe."""

from .cap_arm import *
from .demo import prepare
from .guard import Guard


def demo(lab):
    truth = np.load(out / "truth.npz")
    assert lab.n == 1
    rows = []
    dec = []
    tick_ms = []
    for i in (0, 1, 2, 3, 12, 13, 14, 15, 24, 25, 26, 27):
        s = int(truth["side"][i])
        k = int(truth["kind"][i])
        estimated = truth["centers"][i].copy()
        lab.reset(np.array([s]), truth["q"][i : i + 1], estimated[None])

        f = 1

        def observe():
            return View(f, s, lab.q[0].cpu().numpy(), lab.dq[0].cpu().numpy(), estimated, k)

        guard = Guard(lab, estimated[None])
        arm = Arm(observe(), lab.ctrl, observe=observe)
        center = estimated[k]
        pref = quat(orientation(truth["yaw"][i]))[0]
        t = now()
        req = prepare(arm, center, pref)
        dec.append((now() - t) * 1000)
        elapsed = now()
        samples = []
        cmdtime = None
        for f in range(1, 109):
            v = observe()
            t = now()
            halt = bool(
                any((guard.check(lab.sub[:, u]) < 0.005).any() for u in range(3))
                or (lab.drift[:, 1] > 0.005).any()
                or (lab.peak > 1.16).any()
                or (lab.excess > 0.001).any()
                or (lab.drift[:, 0] > 0.06).any()
            )
            z = arm.tick(f, v.q, v.dq, protect=halt)
            cmd = lab.tensor(z)[None]
            if (
                arm.active is not None
                and (guard.check(lab.q + (cmd - lab.q).clamp(-0.05, 0.05)) < 0.005).any()
            ):
                req.status = "protected"
                del req.mem
                arm.active = None
                cmd = lab.q
            tick_ms.append((now() - t) * 1000)
            if cmdtime is None:
                cmdtime = tick_ms[-1]
            if arm.active is None:
                break
            lab.tick(cmd)
            samples.append(torch.cat((lab.q, lab.dq, cmd, lab.link()), 1)[0].cpu().numpy())
        for _ in range(5):
            lab.tick(lab.q)
        j = req.selected
        achieved = lab.link()[0].cpu().numpy()
        actual = achieved.tolist()
        err = None
        if j >= 0:
            p = req.paths[j, 0]
            err = [
                float(norm(achieved[:3] - p[:3]) * 1000),
                float(
                    np.degrees(Rot.from_matrix(rotation(achieved[3:]) @ rotation(p[3:]).T).magnitude())
                ),
            ]
        rec = dict(
            id=i,
            side=s,
            start=int(truth["start"][i]),
            kind=k,
            position_hint_W=center.tolist(),
            orientation_hint_W=pref.tolist(),
            selected=j,
            status=req.status,
            reject=req.reason.tolist() if hasattr(req.reason, "tolist") else req.reason,
            candidate_scores=req.evidence.tolist(),
            reference=req.paths[0, 0].tolist(),
            target=req.paths[j, 0].tolist() if j >= 0 else None,
            delta_yaw=float(req.offsets[j]) if j >= 0 else None,
            actual=actual,
            error_mm_deg=err,
            elapsed_s=len(samples) / 20,
            decision_ms=dec[-1],
            first_cmd_ms=cmdtime,
            wall_s=now() - elapsed,
            path="direct/pregrasp only",
        )
        print("CaP", i, j, req.status, err)
        np.save(out / f"live{i}.npy", np.array(samples))
        rows.append(rec)
    (out / "live.json").write_text(json.dumps(rows, indent=2))
    print("time ms", np.percentile(dec[1:], [50, 95]), np.percentile(tick_ms, [50, 95]))
    np.savez(out / "live_latency.npz", decision=dec, control=tick_ms)
