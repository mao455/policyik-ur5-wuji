"""Only synthetic scene constructor sees fixture transforms. Capture five RGB feeds, no depth."""

import os, sys, traceback, time
from . import out, bench

start = time.perf_counter()
from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True, enable_cameras=True)
try:
    from p1.scene import *
    from collector.cameras import CameraRig
    from collector.config import CameraCollectConfig, _apply_robot_wrist_camera_profile
    import cv2

    def main(split):
        lab = Lab(1)
        sim.DomeLightCfg(intensity=1800).func("/World/Light", sim.DomeLightCfg(intensity=1800))
        cfg = yaml.safe_load((bench / "configs/collect/default.yaml").read_text())
        _apply_robot_wrist_camera_profile(cfg, "multi_ur5_wuji_with_flange")
        cameras = [
            CameraCollectConfig.from_dict(x) for x in cfg["camera_list"] if x["id"] != "cam_chest"
        ]
        assert len(cameras) == 5
        rig = CameraRig(lab.sim, cameras, True, False, lab.robot)
        lab.sim.reset()
        rig.initialize_after_reset()
        specs = {}
        for c in cameras:
            d = vars(c).copy()
            if c.mount_type == "world":
                d["ros"] = CameraRig._look_at_quat_wxyz(
                    np.array(c.position), np.array(c.target)
                ).tolist()
            specs[c.camera_id] = d
        if (out / "cameras.json").exists():
            assert (out / "cameras.json").read_text() == json.dumps(specs, indent=2)
        else:
            (out / "cameras.json").write_text(json.dumps(specs, indent=2))
        z = dict(np.load(out / "truth.npz"))
        folder = out / "frames"
        folder.mkdir(exist_ok=True)
        cases = [(i, 0) for i in np.where(z["split"] == split)[0]]
        if split == "dev":
            cases = [(i, 73) for i in [0, 4, 8, 12]] + cases
        if split == "test":
            assert (out / "freeze.json").exists()
        latency = []
        if split == "latency":
            from .batch import end_to_end
            from p1.cap_arm import orientation

            public = dict(np.load(out / "public.npz"))
            cases = [(i, 0) for i in range(40)]
            folder = out / "latency"
            folder.mkdir(exist_ok=True)
        for j, (i, deg) in enumerate(cases):
            key = str(i) if not deg else "yaw" + str(i)
            if split != "latency" and (folder / (key + ".npz")).exists():
                continue
            lab.reset(z["side"][i : i + 1], z["q"][i : i + 1], z["centers"][i : i + 1])
            if deg:
                R = Rot.from_euler("z", deg, degrees=True).as_matrix()
                for k in range(1, 5):
                    o = lab.scene["item" + str(k)]
                    state = o.data.root_state_w.clone()
                    state[:, :3] = (
                        lab.tensor(z["centers"][i, k] - R @ obj[k]["origin"]) + lab.scene.env_origins
                    )
                    state[:, 3:7] = lab.tensor(quat(R))
                    o.write_root_state_to_sim(state)
                lab.tick(lab.q)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rig.sync_mounted_camera_poses()
            for _ in range(20 if j == 0 else 5):
                lab.sim.render()
            f = rig.capture(0.05)
            rgb = {k: v.rgb.copy() for k, v in f.items() if v.rgb is not None}
            q = lab.robot.data.joint_pos[0, lab.ids].cpu().numpy()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if split == "latency":
                r = end_to_end(
                    lab,
                    dict(rgb, q=q),
                    int(public["kind"][i]),
                    int(public["side"][i]),
                    public["jig"][i],
                    quat(orientation(public["yaw"][i]))[0],
                    "B",
                    False,
                )
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                latency.append(
                    dict(
                        id=i,
                        status=r,
                        full_ms=(t2 - t0) * 1000,
                        rgb_to_command_ms=(t2 - t1) * 1000,
                        uptime=t2 - start,
                    )
                )
            ts = float(lab.sim.current_time)
            print(
                "capture",
                key,
                "s",
                round(t1 - t0, 4),
                "uptime",
                round(t1 - start, 2),
                "t",
                ts,
                "n",
                len(rgb),
                "errors",
                rig.last_capture_errors,
            )
            if split != "latency":
                np.savez(folder / (key + ".npz"), q=q, stamp=ts, wall=t1 - t0, **rgb)
            if j == 0:
                print("views", [(k, v.shape, v.dtype, float(v.mean())) for k, v in rgb.items()])
                for k, v in rgb.items():
                    cv2.imwrite(str(out / (split + k + ".png")), v[:, :, :3][:, :, ::-1])
                print("K", [(k, v.intrinsic.tolist()) for k, v in f.items()])
            assert len(rgb) == 5 and all(v.shape == (480, 640, 3) and v.std() > 1 for v in rgb.values())
        if latency:
            (out / "latency.json").write_text(json.dumps(latency, indent=2))
            print(
                "cold",
                latency[0],
                "warm",
                np.percentile(
                    [
                        [r["full_ms"], r["rgb_to_command_ms"]]
                        for r in latency[1:]
                        if r["status"] == "ready"
                    ],
                    [50, 95],
                    axis=0,
                ),
            )

    main(sys.argv[1])
    print("RENDER DONE")
    torch.cuda.synchronize()
except BaseException:
    traceback.print_exc()
    os._exit(1)
os._exit(0)
