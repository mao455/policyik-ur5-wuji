from .hand import *
from scipy.optimize import least_squares


def fit(i, target):
    js = [j for j in load(0)[1] if "finger" + str(i) + "_" in j[0] and j[-1]]
    lo, hi = np.array([x[-1] for x in js]).T
    initial = np.array([1.45, 0, 0, 0] if i == 1 else [0.8, 0, 0.6, 0.5])

    def fun(q):
        points = list(shape(0, i, q).values())
        tip = points[-1].mean(0) * 1000
        return np.r_[tip - target, (q - initial) * 0.7]

    return least_squares(fun, initial, bounds=(lo + 0.02, hi - 0.02)).x


if __name__ == "__main__":
    for z in [98, 105, 110, 115, 120, 125]:
        print("K", [74, 20, z])
        for i, (y, delta) in enumerate([(21, -29), (34, 25), (6, 25)], 1):
            q = fit(i, [77, y, z + delta])
            pts = np.vstack(list(shape(0, i, q).values())) * 1000
            ds = np.linalg.norm(pts - [74, 20, z], axis=1)
            print(
                i, q.round(3), summary(0, i, q), "dist", round(ds.min(), 1), pts[ds.argmin()].round(1)
            )
