"""Independent post-hoc evaluation only."""

from .vision import *
from . import out
import pandas as pd


def compare(split):
    z = dict(np.load(out / "truth.npz"))
    d = pd.read_csv(out / f"{split}_answers.csv")
    t = z["centers"][d.id, d.kind]
    for m in "ABC":
        delta = (d[[m + c for c in "xyz"]].values - t) * 1000
        d[m + "err"] = norm(delta)
        d[m + "xy"] = norm(delta[:, :2])
        d[[m + "bias_" + c for c in "xyz"]] = delta
        print(
            m,
            "xyz",
            np.round(np.nanmean(delta, 0), 3),
            "xy",
            np.round(np.nanpercentile(d[m + "xy"], [50, 90, 95]), 3),
            "3d",
            np.round(np.nanpercentile(d[m + "err"], [50, 90, 95]), 3),
            *[int((d[m + "err"] < x).sum()) for x in [5, 10]],
            "missing",
            d[m + "err"].isna().sum(),
            "latency",
            np.round(np.percentile(d[m + "_ms"], [50, 95]), 3),
        )
    print("corr", d.Aerr.corr(d.Berr), "bad fixes", ((d.Aerr < 10) & (d.Cerr >= 10)).sum())
    print(d.groupby("kind")[["Aerr", "Berr", "Cerr"]].agg(["count", "median", "max"]).round(2))
    print(">10mm or missing", d[(d.Aerr >= 10) | d.Aerr.isna()].id.tolist())
    d.to_csv(out / f"{split}_optics.csv", index=False)


if __name__ == "__main__":
    import sys

    compare(sys.argv[1])
