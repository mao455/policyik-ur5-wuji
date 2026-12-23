"""Create immutable main comparison manifest before any test frames exist."""

from .service import *
from . import root
import pandas as pd


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check():
    h = json.loads((root / "lock.json").read_text())
    for path, value in h["sha256"].items():
        assert digest(path) == value, path


if __name__ == "__main__":
    f = pd.read_csv(root / "requests.csv")
    assert not (root / "test_est.csv").exists()
    assert not (root / "rgb/16.npz").exists()
    assert f.layout.nunique() == 40 and f.groupby("layout").split.nunique().max() == 1
    assert f.groupby("layout").side.nunique().min() == 2
    files = [
        "p3/" + key + ".py"
        for key in [
            "engine",
            "safety",
            "service",
            "scene",
            "metrics",
            "capture",
            "hand",
            "layouts",
            "sim",
            "trial",
        ]
    ]
    files += [
        "core.py",
        "controller.py",
        "robot.py",
        "p1/cap_arm.py",
        "p1/guard.py",
        "p1/geometry.py",
        "p2/service.py",
        "p2/vision.py",
        "artifacts/best.pt",
        "outputs/p2/cameras.json",
        "outputs/p1/calibration.json",
        "data/robot.json",
        obj[3]["path"],
    ]
    files += [
        str(root / path)
        for path in (
            "constructor.csv",
            "requests.csv",
            "dev_est.csv",
            "yaw32_results.csv",
            "local32_results.csv",
            "chosen.csv",
        )
    ]
    config = dict(
        base="aad517b",
        control=20,
        physics=60,
        steps=TICKS,
        hand=handprogram(np.array([0, 1])).tolist(),
        K_mm=K.tolist(),
        delta=OFF.tolist(),
        seed=31022,
        force_N=6,
        margin_mm=5,
        dir="toward X=0",
        lift_mm=50,
        max_slip_mm=15,
        xy_mm=15,
        lateral_mm=10,
        terminal_motion_mm=5,
        hold=60,
        end=30,
        vision="P2 B",
        clones=32,
        policy="3400",
        test=f[f.split == "test"].id.tolist(),
        methods=["C8 IK", "S1 IK", "C8 PPO", "S1 PPO"],
        metric="all registered requests, both sides, cluster by layout",
        sha256={p: digest(p) for p in files},
    )
    with (root / "lock.json").open("x") as h:
        json.dump(config, h, indent=2)
    check()
    print("frozen", digest(root / "lock.json"))
