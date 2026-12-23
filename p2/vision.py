"""RGB only. No simulator or episode metadata. Nominal fixed cameras, wrist FK from measured q."""

from . import out
from p1.geometry import np, Rot, rotation, fk, extent, norm, json
import cv2, time
from scipy.optimize import least_squares

cv2.setNumThreads(1)
cams = json.loads((out / "cameras.json").read_text())
ideal = np.array([0, 0.07565, 0.03339, 0.02127, 0.04735])


def camera(key, q):
    c = cams[key]
    if c["mount_type"] == "world":
        return (
            np.array(c["position"]),
            rotation(c["ros"]),
            640 * c["focal_length"] / c["horizontal_aperture"],
            None,
        )
    idx = int(key.endswith("left"))
    wrist = fk(q[idx : idx + 1], np.array([idx]))[0, 6]
    return (
        wrist[:3, 3] + wrist[:3, :3] @ c["offset_xyz"],
        wrist[:3, :3] @ Rot.from_euler("xyz", c["offset_rpy"]).as_matrix(),
        c["fisheye_camera_matrix"][0][0],
        np.array(c["fisheye_distortion_coefficients"]),
    )


def project(x, cam):
    o, R, f, d = cam
    a = (x - o) @ R
    uv = a[..., :2] / np.maximum(1e-9, a[..., 2:])
    if d is not None:
        r = norm(uv)
        th = np.arctan(r)
        uv = (
            uv
            * (
                (th * (1 + np.polynomial.polynomial.polyval(th**2, np.r_[0, d]))) / np.maximum(r, 1e-10)
            )[..., None]
        )
    return uv * f + [320.0, 240.0]


def rays(uv, cam):
    o, R, f, d = cam
    a = (np.asarray(uv, float).reshape(-1, 2) - [320.0, 240.0]) / f
    if d is not None:
        a = cv2.fisheye.undistortPoints(a.reshape(-1, 1, 2), np.eye(3), d).reshape(-1, 2)
    r = np.c_[a, np.ones(len(a))] @ R.T
    return r / norm(r)[:, None]


def mask(rgb, k):
    r, g, b = cv2.split(rgb)
    if k == 4:
        return cv2.inRange(rgb, (202, 118, 0), (255, 232, 138))
    if k == 2:
        return cv2.inRange(rgb, (160, 181, 0), (255, 255, 165))
    return cv2.inRange(rgb, (196, 195, 192), (255, 255, 255))


def single(image, k, s):
    cam = camera("cam_overhead", None)
    o, R, f, _ = cam
    h = 0.75 + extent[k, 2]
    size = f * ideal[k] / (o[2] - h)
    m = mask(image, k)
    contours = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    result = []
    for ct in contours:
        x, y, w, t = cv2.boundingRect(ct)
        if not 0.7 * size < w < 3 * size or not 0.7 * size < t < 3 * size:
            continue
        u = np.array([x + w / 2, y + t / 2])
        d = rays(u, cam)[0]
        p = o + d * ((h - o[2]) / d[2])
        if not 0.06 < p[0] * (1 - 2 * s) < 0.46 or not -0.14 < p[1] < 0.33:
            continue
        area = cv2.contourArea(ct)
        error = (
            abs(w / (2 * size) - 1) + abs(t / (2 * size) - 1) + 0.4 * abs(area / (np.pi * size**2) - 1)
        )
        result.append((error, p))
    if not result:
        return None, None
    err, p = min(result, key=lambda x: x[0])
    return (p, err) if err < 1.15 else (None, err)


def fit(frames, q, k, p):
    if p is None:
        return None, dict(flag="no association", support=0)
    groups = []
    report = {}
    for name in cams:
        cam = camera(name, q)
        o, R, f, d = cam
        cam_p = (p - o) @ R
        if cam_p[2] <= ideal[k]:
            continue
        uv = project(p, cam)
        if not (20 < uv[0] < 620 and 20 < uv[1] < 460):
            continue
        if d is not None and norm(uv - [320, 240]) > 200:
            continue
        radius = f * ideal[k] / cam_p[2]
        if radius < 4:
            continue
        low = np.maximum(0, np.floor(uv - 1.75 * radius - 4)).astype(int)
        high = np.minimum([640, 480], np.ceil(uv + 1.75 * radius + 4)).astype(int)
        im = frames[name][low[1] : high[1], low[0] : high[0]]
        m = mask(im, k)
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (3, 3), 0.65), 18, 45)
        edges = cv2.bitwise_or(edges, cv2.Canny(m, 50, 150))
        pix = np.argwhere(edges > 0)[:, ::-1] + low + 0.5
        if k == 1:
            # The dark curved seams split the white panels. Close holes, then use the outer contour.
            merged = cv2.morphologyEx(
                m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            )
            contours = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            if contours:
                ct = max(contours, key=cv2.contourArea)
                if cv2.contourArea(ct) > 0.42 * np.pi * radius**2:
                    pix = ct[:, 0] + low + 0.5
        if len(pix) < 9:
            continue
        rr = rays(pix, cam)
        dev = abs(norm(np.cross(rr, p - o)) - ideal[k])
        take = dev < (0.036 if k == 1 else max(0.005, ideal[k] * 0.23))
        rr = rr[take]
        sectors = np.unique(np.floor(np.arctan2(*(pix[take] - uv).T) * 8 / np.pi)).size
        report[name] = [int(take.sum()), int(len(take) - take.sum()), sectors]
        if len(rr) < 9 or sectors < 7:
            continue
        groups.append((name, o, rr))
    if len(groups) < 2:
        return None, dict(flag="too few contours", support=len(groups), views=report)

    def residual(x):
        a = [(norm(np.cross(rr, x - o)) - ideal[k]) * 1e3 for _, o, rr in groups]
        return np.r_[np.concatenate(a), np.repeat((x[2] - 0.75 - extent[k, 2]) * 1000, 30)]

    sol = least_squares(residual, p, loss="cauchy", f_scale=1.5, max_nfev=12)
    e = abs(sol.fun[:-30])
    support = len(groups)
    info = dict(
        flag="ok",
        support=support,
        views=report,
        med_mm=float(np.median(e)),
        outlier=float((e > 3).mean()),
        shift_mm=float(norm(sol.x - p) * 1000),
    )
    if info["shift_mm"] > (36 if k == 1 else 25) or info["med_mm"] > 3.2:
        info["flag"] = "inconsistent"
        return None, info
    return sol.x, info


def estimate(frames, q, k, s, method="C"):
    a, err = single(frames["cam_overhead"], k, s)
    if method == "A":
        return a
    b, info = fit(frames, q, k, a)
    if method == "B":
        return b
    return fuse(a, b, info, err)


def fuse(a, b, info, err):
    if b is not None and info["med_mm"] < 2.3 and info["outlier"] < 0.45 and info["shift_mm"] < 32:
        return b
    if a is not None and err < 0.58:
        return a
    return None


def offline(split):
    import pandas as pd

    pub = dict(np.load(out / "public.npz"))
    ids = range(80) if split == "dev" else range(80, 336)
    if split == "test":
        assert (out / "freeze.json").exists()
    answers = []
    for i in ids:
        f = dict(np.load(out / f"frames/{i}.npz"))
        s, k = map(int, (pub["side"][i], pub["kind"][i]))
        assert len([name for name in cams if name in f]) == 5
        t = time.perf_counter()
        a, err = single(f["cam_overhead"], k, s)
        t1 = time.perf_counter()
        b, det = fit(f, f["q"], k, a)
        t2 = time.perf_counter()
        c = fuse(a, b, det, err)
        t3 = time.perf_counter()
        r = dict(
            id=i,
            side=s,
            kind=k,
            stamp=float(f["stamp"]),
            A_ms=(t1 - t) * 1000,
            B_ms=(t2 - t) * 1000,
            C_ms=(t3 - t) * 1000,
            coarse_err=err,
            info=json.dumps(det),
            views=det["support"],
            fusion="reject" if c is None else ("B" if c is b else "A"),
        )
        for m, x in zip("ABC", [a, b, c]):
            for j, axis in enumerate("xyz"):
                r[m + axis] = float(x[j]) if x is not None else np.nan
        answers.append(r)
    df = pd.DataFrame(answers)
    df.to_csv(out / f"{split}_answers.csv", index=False)
    print(df.groupby(["kind", "fusion"]).size())


if __name__ == "__main__":
    import sys

    offline(sys.argv[1])
