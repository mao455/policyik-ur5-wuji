"""One development request through a live scheduler. No rollout, target or outcome lookup."""

import time
from . import root
import os
import traceback

start = time.perf_counter()
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, enable_cameras=True)


def run():
    from .scene import Lab, sim, yaml
    from .capture import (
        CameraRig,
        CameraCollectConfig,
        _apply_robot_wrist_camera_profile,
        bench,
        single,
        fit,
    )
    from .engine import rollout
    from .service import ShiftArm, View, scene, quat, orientation, now, candidates
    import pandas as pd
    import numpy as np
    import json
    from .metrics import metrics

    lab = Lab(1)
    sim.DomeLightCfg(intensity=1800).func("/World/Light", sim.DomeLightCfg(intensity=1800))
    cfg = yaml.safe_load((bench / "configs/collect/default.yaml").read_text())
    _apply_robot_wrist_camera_profile(cfg, "multi_ur5_wuji_with_flange")
    cams = [CameraCollectConfig.from_dict(x) for x in cfg["camera_list"] if x["id"] != "cam_chest"]
    rig = CameraRig(lab.sim, cams, True, False, lab.robot)
    lab.sim.reset()
    rig.initialize_after_reset()
    pv = lab.ball._physics_sim_view
    lab.cv = pv.create_rigid_contact_view("/World/envs/env_*/Robot/(" + "|".join(lab.names) + ")")
    lab.ballcv = pv.create_rigid_contact_view("/World/envs/env_*/Object3")
    a = pd.read_csv(root / "constructor.csv").iloc[0]
    assert a.split == "dev" and a.side == 0
    q = a[["q" + str(j) for j in range(6)]].values.astype(float)
    lab.initial(np.array([0]), q[None], np.array([[a.x, a.y, a.z]]))
    rig.sync_mounted_camera_poses()
    for _ in range(20):
        lab.sim.render()
    rig.capture(0.05)

    def perceive():
        rig.sync_mounted_camera_poses()
        for _ in range(6):
            lab.sim.render()
        frames = rig.capture(0.05)
        rgb = {k: v.rgb.copy() for k, v in frames.items()}
        qq = lab.robot.data.joint_pos[0, lab.ids].cpu().numpy()
        top, err = single(rgb["cam_overhead"], 3, 0)
        return fit(rgb, qq, 3, top)

    perceive()
    t0 = now()
    p_est, info = perceive()
    t1 = now()
    if p_est is None:
        raise RuntimeError("Rejected RGB estimate")
    q_pref = quat(orientation(a.yaw))[0]
    delta_W = np.array([a.dx, a.dy, 0.0])
    v = View(1, 0, lab.q.cpu().numpy()[0], lab.dq.cpu().numpy()[0], scene(p_est[None])[0], 3)

    def dispatch(r):
        j = r.selected
        _, k, paths = candidates(r, "yaw")
        row = dict(
            id=0,
            side=0,
            layout=0,
            split="dev",
            group="yaw",
            rule="C8",
            method="IK",
            dir=1,
            reject=0,
            pick=j,
            j=j,
            angle_id=j,
            dx=a.dx,
            dy=a.dy,
            info=json.dumps(info),
        )
        for key, vec in [
            ("q", v.q),
            ("dq", v.dq),
            ("p", r.center),
            ("pref", q_pref),
            ("ik", r.ik[j]),
            ("path", paths[j].ravel()),
            ("k", k[j]),
        ]:
            row.update({key + str(i): value for i, value in enumerate(vec)})
        df = pd.DataFrame([row])
        # Retain the very same scene after perception, verify that no reset is requested.
        original = lab.initial

        def initialized(side, joints, centers):
            assert np.array_equal(side, [0]) and np.allclose(joints, v.q)

        lab.initial = initialized
        t2 = now()
        try:
            rollout(lab, df, "live")
        finally:
            lab.initial = original
        t3 = now()
        df.to_csv(root / "live_plan.csv", index=False)
        r.status = "executed"
        r.wall = dict(
            cold_s=t0 - start, vision_ms=1000 * (t1 - t0), ready_ms=1000 * (t2 - t0), full_s=t3 - t0
        )

    right_arm = ShiftArm(v, lab.ctrl, scheduler=dispatch)
    request = right_arm.pick_and_shift(
        position_hint_W=p_est, orientation_hint_W=q_pref, intent="sphere_top", displacement_W=delta_W
    )
    if request.status != "executed":
        raise RuntimeError(request.status)
    d = metrics("live").iloc[0]
    data = dict(
        position_hint_W=p_est.tolist(),
        orientation_hint_W=q_pref.tolist(),
        displacement_W=delta_W.tolist(),
        candidate=int(request.selected),
        reason=d.reason,
        slip_mm=float(d.slip),
        tail_xy_mm=float(d.tail_xy),
        **request.wall,
    )
    (root / "live.json").write_text(json.dumps(data, indent=2))
    print(data)


try:
    run()
except BaseException:
    traceback.print_exc()
    os._exit(1)
os._exit(0)
