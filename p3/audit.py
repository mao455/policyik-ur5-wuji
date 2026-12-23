"""Post-lock independent consistency checks and recorded direction reversals."""

from .freeze import check, root
from .service import CUT, norm, rotation
import pandas as pd
import numpy as np
from .playback import play
from pathlib import Path
import cv2


def audit():
    check()
    d = pd.read_csv(root / "test_results.csv")
    t = np.load(root / "test.npz")
    raw = t["traj"]
    u = t["control"]
    assert raw.shape == (256, 45 + 3 * sum(np.diff(np.r_[0, CUT])), 155)
    assert np.isfinite(raw).all() and np.isfinite(u).all()
    assert (
        d.groupby(["id", "rule"])[["j"] + ["path" + str(i) for i in range(28)]].nunique().max().max()
        == 1
    )
    assert (
        d.groupby("id")[["q" + str(i) for i in range(6)] + ["p0", "p1", "p2"]].nunique().max().max()
        == 1
    )
    for i in range(1, 4):
        print(
            "reset err mm, q",
            norm(t["start"][64 * i : 64 * i + 64] - t["start"][:64]).max() * 1000,
            abs(raw[64 * i : 64 * i + 64, 44, :6] - raw[:64, 44, :6]).max(),
        )
    print(
        "limits",
        d[["min_table_mm", "passive", "max_speed", "max_force", "max_hand_speed"]].agg(["min", "max"]),
    )
    print("guard", d[d.protection].groupby(["method", "rule", "stage", "guard_idx"]).size())
    print(
        "switches",
        d.groupby(["method", "rule"])[["q5_out", "q5_neg", "q5_sw_bad", "q5_sw_n", "q5_sw_neg"]].sum(),
    )
    print("duration", d.groupby(["method", "rule"]).duration.agg(["min", "median", "max"]))
    print(
        "warm rgb time",
        pd.read_csv(root / "test_est.csv").iloc[1:][["latency", "vision"]].quantile([0.5, 0.95]),
    )
    print(
        "tail",
        d[d.success]
        .groupby(["rule", "method"])[["tail_h", "slip", "tail_xy", "max_force", "lift_wobble"]]
        .median()
        .round(3)
        .to_string(),
    )
    for name in ("yaw32", "local32"):
        b = pd.read_csv(root / f"{name}_prefix.csv")
        print(
            name,
            b[b.held][["start", "end_rel", "ball_max", "qdiff"]].max(),
            (b.different & b.held).sum(),
        )
    for mode in ("yaw32", "confirm"):
        z = np.load(root / f"{mode}.npz")["traj"]
        m = pd.read_csv(root / f"{mode}_results.csv")
        print("cross", mode)
        for j in (0, 6):
            a = m[(m.group == "yaw") & (m.id == 11) & (m.j == j)]
            if len(a) != 2:
                continue
            i, l = a.row
            end = 45 + 3 * CUT[5]
            print("candidate", j, "prefix delta", abs(z[i, :end] - z[l, :end]).max())
            for v in a.itertuples():
                r = z[v.row, end:]
                rel = np.einsum("ij,ijk->ik", r[:, 59:62] - r[:, 52:55], rotation(r[:, 55:59]))
                loss = np.flatnonzero(r[:, 77:].max(1) <= 0.01)
                print(
                    v.dir,
                    v.success,
                    round(v.slip, 3),
                    "first zero",
                    loss[0] / 60 if len(loss) else None,
                    "peak hand vertical jerk proxy mm",
                    abs(np.diff(r[2::3, 54], n=2)).max() * 1e3,
                )
                if mode == "yaw32":
                    play(mode, v.row, "switch_" + str(j) + ("_plus" if v.dir == 1 else "_minus"))
    for p in (root / "replay").glob("*.mp4"):
        video = cv2.VideoCapture(str(p))
        assert video.isOpened()
        count = 0
        while video.read()[0]:
            count += 1
        assert count == int(video.get(cv2.CAP_PROP_FRAME_COUNT)) and count > 0
        video.release()
        print(p.name, count)


if __name__ == "__main__":
    audit()
