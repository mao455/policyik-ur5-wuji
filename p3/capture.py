from .scene import *
from . import root
from p2.vision import single, fit, cams
from p2 import bench
from collector.cameras import CameraRig
from collector.config import CameraCollectConfig, _apply_robot_wrist_camera_profile
import pandas as pd
import cv2


def render(mode):
    split = mode[3:]
    if split == "test":
        from .freeze import check

        check()
    import faulthandler

    faulthandler.dump_traceback_later(35, repeat=True)
    lab = Lab(1)
    sim.DomeLightCfg(intensity=1800).func("/World/Light", sim.DomeLightCfg(intensity=1800))
    cfg = yaml.safe_load((bench / "configs/collect/default.yaml").read_text())
    _apply_robot_wrist_camera_profile(cfg, "multi_ur5_wuji_with_flange")
    cameras = [CameraCollectConfig.from_dict(x) for x in cfg["camera_list"] if x["id"] != "cam_chest"]
    rig = CameraRig(lab.sim, cameras, True, False, lab.robot)
    lab.sim.reset()
    rig.initialize_after_reset()
    print("reset ok")
    pv = lab.ball._physics_sim_view
    lab.cv = pv.create_rigid_contact_view("/World/envs/env_*/Robot/(" + "|".join(lab.names) + ")")
    lab.ballcv = pv.create_rigid_contact_view("/World/envs/env_*/Object3")
    print("camera sensors ok")
    folder = root / "rgb"
    folder.mkdir(exist_ok=True)
    df = pd.read_csv(root / "constructor.csv")
    results = []
    for j, r in enumerate(df[df.split == split].itertuples()):
        q = np.array([[getattr(r, "q" + str(k)) for k in range(6)]])
        lab.initial(np.array([r.side]), q, np.array([[r.x, r.y, r.z]]))
        torch.cuda.synchronize()
        t = time.perf_counter()
        rig.sync_mounted_camera_poses()
        for _ in range(20 if j == 0 else 6):
            lab.sim.render()
        frames = rig.capture(0.05)
        rgb = {k: v.rgb.copy() for k, v in frames.items() if v.rgb is not None}
        qq = lab.robot.data.joint_pos[0, lab.ids].cpu().numpy()
        torch.cuda.synchronize()
        u = time.perf_counter()
        if len(rgb) == 5 and all(im.shape == (480, 640, 3) and im.std() > 1 for im in rgb.values()):
            a, score = single(rgb["cam_overhead"], 3, r.side)
            b, info = fit(rgb, qq, 3, a)
        else:
            a = score = b = None
            info = {"flag": "missing or invalid frame"}
        v = time.perf_counter()
        print("RGB", r.id, a, b, info["flag"], len(rgb))
        np.savez(folder / f"{r.id}.npz", **rgb, q=qq, time=float(lab.sim.current_time))
        np.save(folder / f"{r.id}_audit.npy", torch.cat(lab.raw, 1).cpu().numpy())
        results.append(
            dict(
                id=r.id,
                views=len(rgb),
                info=json.dumps(info),
                confidence=score,
                latency=(v - t) * 1000,
                vision=(v - u) * 1000,
                **{
                    k + str(l): x
                    for k, vec in [("a", a), ("b", b)]
                    for l, x in enumerate(vec if vec is not None else [np.nan] * 3)
                },
            )
        )
    pd.DataFrame(results).to_csv(root / f"{split}_est.csv", index=False)
