"""Independent RGB-only secondary study, fixed fixtures, P2 air probe only."""

from .capture import *
from .capture import _apply_robot_wrist_camera_profile
from p1.scene import Lab
from p2 import vision
from p2.service import request
from p2.layout import generate
import p1.experiment as probe


def run():
    lab = Lab(1)
    sim.DomeLightCfg(intensity=1800).func("/World/Light", sim.DomeLightCfg(intensity=1800))
    cfg = yaml.safe_load((bench / "configs/collect/default.yaml").read_text())
    _apply_robot_wrist_camera_profile(cfg, "multi_ur5_wuji_with_flange")
    cams = [CameraCollectConfig.from_dict(x) for x in cfg["camera_list"] if x["id"] != "cam_chest"]
    rig = CameraRig(lab.sim, cams, True, False, lab.robot)
    lab.sim.reset()
    rig.initialize_after_reset()
    folder = root / "clutter"
    folder.mkdir(exist_ok=True)
    data = generate("extra", 8, 31033)[::2]
    raw = vision.mask

    def closed(im, k):
        m = raw(im, k)
        if k == 1:
            m = cv2.morphologyEx(
                m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            )
        return m

    vision.mask = closed
    truth = []
    rows = []
    trials = []
    for i, (layout, _, s, start, k, c, q, yaw, _) in enumerate(data):
        # Place one foreground distractor on the incoming stereo ray.
        c = c.copy()
        occ = layout >= 4
        near = next(j for j in range(1, 5) if j != k)
        mid = np.array([0.255, 0.028])
        c[k, :2] = mid + (c[k, :2] - mid) * 0.23
        c[near, :2] = c[k, :2] + [0, -radii[k] - radii[near] - 0.009] if occ else [0.53, -0.21]
        truth.append(c)
        lab.reset(np.array([s]), q[None], c[None])
        rig.sync_mounted_camera_poses()
        for _ in range(20 if i == 0 else 6):
            lab.sim.render()
        rgb = {key: v.rgb.copy() for key, v in rig.capture(0.05).items() if v.rgb is not None}
        qq = lab.robot.data.joint_pos[0, lab.ids].cpu().numpy()
        np.savez(folder / f"{i}.npz", q=qq, **rgb)
        t0 = time.perf_counter()
        a, err = vision.single(rgb["cam_overhead"], k, s)
        t1 = time.perf_counter()
        b, info = vision.fit(rgb, qq, k, a)
        t2 = time.perf_counter()
        disagree = (a is None) != (b is None) or (
            a is not None and b is not None and norm(a - b) > 0.0005
        )
        for key, p, ms in [("overhead", a, t1 - t0), ("multi", b, t2 - t0)]:
            row = dict(
                id=i,
                layout=layout,
                kind=k,
                occluder=occ,
                method=key,
                ms=ms * 1000,
                reject=p is None,
                info=json.dumps(info),
                paired=disagree,
                err=norm(p - c[k]) * 1000 if p is not None else np.nan,
                success=False,
            )
            rows.append(row)
            if p is None or not disagree:
                continue
            jig = c.copy()
            jig[k] = np.nan
            arm, r = request(lab.ctrl, p, quat(orientation(yaw))[0], q, np.zeros(6), jig, s, k, True)
            if r.selected < 0:
                continue
            rec = dict(id=i, side=s, kind=k, mode="direct", proposal=r.selected)
            for key, vec in [
                ("obs", r.view.centers.ravel()),
                ("goal", r.paths[r.selected].ravel()),
                ("q", q),
                ("ik", r.ik[r.selected]),
            ]:
                rec.update({key + str(l): v for l, v in enumerate(vec)})
            trials.append((row, rec))
    probe.out = folder
    np.savez(folder / "truth.npz", centers=truth)
    for j, (row, rec) in enumerate(trials):
        a = probe.host(lab, pd.DataFrame([rec]), "probe", j)[0]
        row.update(success=a["success"], reason=a["reason"], trace=a["trace"])
    d = pd.DataFrame(rows)
    d.to_csv(folder / "result.csv", index=False)
    print(
        d.groupby(["kind", "occluder", "method"])[["reject", "err", "ms", "paired", "success"]]
        .mean()
        .round(2)
    )
