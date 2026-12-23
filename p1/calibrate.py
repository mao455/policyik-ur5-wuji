from prepare import *
import yaml, trimesh
from replay import transform
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .paths import out

bench = Path("../bench/data/Bench2Dex")


def objects():
    f = bench / "scenes/27_ball_box_loading.yaml"
    scene = yaml.safe_load(f.read_text())
    ans = []
    for spec in scene["objects"]:
        name = spec["asset"]
        a = scene["assets"][name]
        usd = (f.parent / a["path"]).resolve()
        stage = Usd.Stage.Open(str(usd))
        prim = stage.GetDefaultPrim()
        box = (
            UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
            .ComputeUntransformedBound(prim)
            .ComputeAlignedRange()
        )
        bounds = np.array([box.GetMin(), box.GetMax()]) * a["scale"]
        r = R.from_euler("xyz", spec["rpy_deg"], degrees=True)
        extent = abs(r.as_matrix()) @ np.ptp(bounds, 0) / 2
        ans.append(
            dict(
                name=name,
                path=str(usd),
                sha=sha(usd),
                scale=a["scale"],
                extent=extent.tolist(),
                radius=round(float(max(extent)) + 0.001, 6),
                origin=r.apply(bounds.mean(0)).tolist(),
                rotation=np.roll(r.as_quat(), 1).tolist(),
            )
        )
    return ans


def calibrate():
    doc = ET.parse(urdf)
    mesh = {}
    for l in doc.findall("link"):
        c = l.find("collision")
        if c is None or c.find("geometry/mesh") is None:
            continue
        m = c.find("geometry/mesh")
        v = trimesh.load(urdf.parent / m.get("filename")).vertices * vec(m.get("scale", "1 1 1"))
        H = transform(c)
        mesh[l.get("name")] = v @ H[:3, :3].T + H[:3, 3]

    # Each sphere encloses all vertices in one axial slice of a link collision mesh.
    def bound(v, n):
        axis = np.linalg.svd(np.cov(v.T))[0][:, 0]
        a = v @ axis
        ends = np.linspace(a.min(), a.max(), n + 1)
        balls = []
        for lo, hi in zip(ends, ends[1:]):
            pts = v[(a >= lo - 1e-8) & (a <= hi + 1e-8)]
            if len(pts):
                p = (pts.min(0) + pts.max(0)) / 2
                balls.append([*p, np.linalg.norm(pts - p, axis=1).max() + 0.001])
        return balls

    joints = doc.findall("joint")
    hands = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for s, side in enumerate(("right", "left")):
        prefix = ["", "L_arm_"][s]
        # link groups: 0 base, 1..6 moving, 7 palm and fingers. Express in native frames.
        hosts = [prefix + "base_link_inertia"] + [prefix + j.replace("joint", "link") for j in names]
        hosts[1:3] = [prefix + "shoulder_link", prefix + "upper_arm_link"]
        hosts[3] = prefix + "forearm_link"
        hosts.append(tcp[s])
        T = {k: (i, np.eye(4)) for i, k in enumerate(hosts)}
        for j in joints:
            child = j.find("child").get("link")
            parent = j.find("parent").get("link")
            if parent not in T or child in T or child == "L_arm_base_link":
                continue
            group, H = T[parent]
            B = H @ transform(j)
            if j.get("name").endswith("finger1_joint1"):
                B[:3, :3] = B[:3, :3] @ R.from_rotvec(0.1 * vec(j.find("axis").get("xyz"))).as_matrix()
            T[child] = (group, B)
        balls = []
        hand = {}
        for link, (group, H) in T.items():
            if link not in mesh:
                continue
            v = mesh[link] @ H[:3, :3].T + H[:3, 3]
            n = [1, 1, 7, 7, 2, 2, 1, 3][group]
            if "finger" in link:
                n = 2
            if group == 7:
                hand[link] = v
            for ball in bound(v, n):
                balls.append([group, *ball])
        palm = hand[tcp[s]]
        thumb = hand[side + "_finger1_tip_link"].mean(0)
        opp = np.mean([hand[side + "_finger%d_tip_link" % k].mean(0) for k in (2, 3)], 0)
        pad = np.array([palm[:, 0].max(), 0, palm[:, 2].max() * 0.75])
        d = pad * 0.5 + 0.25 * (thumb + opp)
        d[0] = pad[0]
        forward = max(x[1] + x[-1] for x in balls if x[0] == 7)
        hands.append(
            dict(
                d=d.tolist(),
                pad=pad.tolist(),
                thumb=thumb.tolist(),
                opp=opp.tolist(),
                reach=forward - d[0],
                balls=balls,
                links=hosts,
            )
        )
        ax = axes[s, 0]
        for v in hand.values():
            h = v[ConvexHull(v[:, 1:]).vertices, 1:] * 1000
            ax.fill(*h.T, color="#2b6079", alpha=0.5)
        ax.scatter(*np.array([pad, thumb, opp])[:, 1:].T * 1000, c="#e3ba43")
        ax.scatter(*d[1:] * 1000, c="red", marker="x")
        ax.set(
            title=side + " hand / pad, thumb, opposition, K",
            xlabel="local y (mm)",
            ylabel="local z (mm)",
            aspect="equal",
        )
        ax = axes[s, 1]
        theta = np.linspace(-np.pi, np.pi, 73)
        z = np.stack((np.sin(theta), np.cos(theta), np.zeros_like(theta)), 1)
        x = np.broadcast_to([0, 0, -1], z.shape)
        RR = np.stack([x, np.cross(z, x), z], 2)
        p = -(RR @ d)
        assert np.max(abs(p + RR @ d)) < 1e-12
        ax.plot(*p[:, :2].T * 1000, c="#167879")
        ax.scatter(0, 0, c="red", marker="x")
        ax.set(title="World TCP orbit / fixed K", xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
    fig.savefig(out / "calibration.png", dpi=130)
    result = dict(urdf=sha(urdf), usd=sha(usd), objects=objects(), hands=hands)
    (out / "calibration.json").write_text(json.dumps(result, indent=2))
    for h in hands:
        print(h["d"], h["reach"], len(h["balls"]))
    for a in result["objects"]:
        print(a["name"], a["extent"], a["origin"])


if __name__ == "__main__":
    calibrate()
