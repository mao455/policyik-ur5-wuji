from . import root
from p1.geometry import *
import pandas as pd


def sample(split, n, seed, offset):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x = rng.uniform(0.165, 0.355)
        y = rng.uniform(-0.075, 0.10)
        pref = rng.uniform(-95, 95)
        q = home[0] + rng.uniform(-1, 1, 6) * [0.24, 0.14, 0.15, 0.17, 0.16, 0.24]
        for side in (0, 1):
            sign = 1 - 2 * side
            rows.append(
                dict(
                    id=2 * (i + offset) + side,
                    layout=i + offset,
                    side=side,
                    split=split,
                    x=x * sign,
                    y=y,
                    z=0.7743,
                    yaw=pref * sign,
                    dx=-0.1 * sign,
                    dy=0.0,
                    **{"q" + str(j): q[j] * sign for j in range(6)},
                )
            )
    return rows


if __name__ == "__main__":
    df = pd.DataFrame(sample("dev", 8, 31021, 0) + sample("test", 32, 31022, 8))
    df.to_csv(root / "constructor.csv", index=False)
    df.drop(columns=["x", "y", "z"]).to_csv(root / "requests.csv", index=False)
