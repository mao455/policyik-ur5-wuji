"""Synthetic paired layouts for construction only. No P1 holdout trajectories."""

from . import out, p1
from p1.geometry import *
import pandas as pd


def generate(split, n, seed):
    rng = np.random.default_rng(seed)
    records = []
    for l in range(n):
        k = 1 + l % 4
        near = l % 8 < 4
        x = rng.uniform(0.145, 0.395)
        y = rng.uniform(-0.09, 0.11) if near else rng.uniform(0.13, 0.258)
        clutter = (l // 4 + l % 4) % 2 == 1
        # Fixed public jig locations for non-target obstacles, independent of target offsets.
        p = np.zeros((5, 3))
        p[:, 2] = 0.751 + extent[:, 2]
        p[k, :2] = [x, y]
        p[0, :2] = [-0.20, 0.32]
        other = [m for m in range(1, 5) if m != k]
        # One nearby object in the busy condition. The remaining fixed jigs are on the far side.
        p[other[0], :2] = [0.44, -0.20] if clutter else [0.64, 0.22]
        p[other[1], :2] = [-0.53, 0.195]
        p[other[2], :2] = [-0.35, -0.155]
        if norm(p[k] - p[other[0]]) < radii[k] + radii[other[0]] + 0.023:
            p[k, 1] = -0.013
        for m in range(1, 5):
            assert box_dist(p[m] - p[0], extent[0]) > radii[m]
            assert all(norm(p[m] - p[j]) > radii[m] + radii[j] for j in range(1, m))
        init = home[0] + rng.uniform(
            [-0.58, -0.26, -0.26, -0.39, -0.34, -0.7], [0.58, 0.26, 0.26, 0.39, 0.34, 0.7]
        )
        pref = rng.uniform(-35, 35)
        for start in range(2):
            for s in range(2):
                sign = 1 - 2 * s
                records.append(
                    (
                        l,
                        split,
                        s,
                        start,
                        k,
                        p * [sign, 1, 1],
                        (init if start else home[0]) * sign,
                        pref * sign,
                        clutter,
                    )
                )
    return records


def build():
    assert not (out / "truth.npz").exists()
    r = generate("dev", 20, 280071) + generate("test", 64, 280091)
    keys = "layout split side start kind centers q yaw clutter".split()
    z = {k: np.array(v) for k, v in zip(keys, zip(*r))}
    z["layout"][80:] += 20
    np.savez(out / "truth.npz", **z)
    # Fixed jig coordinates are known by design. No target coordinates in public metadata.
    public = {k: z[k] for k in ("side", "kind", "yaw", "q", "clutter")}
    jig = z["centers"].copy()
    jig[np.arange(len(r)), z["kind"]] = np.nan
    np.savez(out / "public.npz", **public, jig=jig)
    pd.DataFrame({k: z[k] for k in keys[:5] + ["clutter"]}).to_csv(out / "splits.csv", index_label="id")
    print(len(r), hashlib.sha256((out / "truth.npz").read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
