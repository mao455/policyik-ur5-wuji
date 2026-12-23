from . import out, bench
from p1.geometry import *
from pxr import Usd, UsdGeom, UsdPhysics
import re, pandas as pd


def read(i):
    a = obj[i]
    stage = Usd.Stage.Open(a["path"])
    (m,) = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    mesh = UsdGeom.Mesh(m)
    v = np.asarray(mesh.GetPointsAttr().Get(), float)
    T = np.array(UsdGeom.Xformable(m).ComputeLocalToWorldTransform(0)).T
    v = (v @ T[:3, :3].T + T[:3, 3]) * a["scale"]
    idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    cnt = np.array(mesh.GetFaceVertexCountsAttr().Get())
    u = np.cumsum(cnt) - cnt
    faces = np.concatenate(
        [
            np.stack((idx[u[cnt > j]], idx[u[cnt > j] + j - 1], idx[u[cnt > j] + j]), 1)
            for j in range(2, cnt.max())
        ]
    )
    return v, faces, str(UsdPhysics.MeshCollisionAPI(m).GetApproximationAttr().Get())


def audit():
    src = bench / "scenes/27_ball_box_loading.yaml"

    def offsets(file):
        return np.array(
            [
                np.fromstring(x, sep=",")
                for x in re.findall(r"object_center_offset['\"]?:\s*\[([^\]]+)\]", file.read_text())
            ]
        )

    off = offsets(src)
    evaluator = offsets(bench / "success/custom/task_27_ball_box_loading.py")
    rows = []
    for i, a in enumerate(obj[1:], 1):
        v, f, mode = read(i)
        bbox = (v.min(0) + v.max(0)) / 2
        fit = np.linalg.lstsq(np.c_[2 * v, np.ones(len(v))], (v * v).sum(1), rcond=None)[0]
        rad = np.sqrt(fit[3] + fit[:3] @ fit[:3])
        assert norm(bbox - off[i - 1]) < 1e-6 and norm(bbox - evaluator[i - 1]) < 1e-6
        for deg in [0, 73]:
            root = np.array([0.2, 0.035, 0.78])
            R = rotation(quat(Rot.from_euler("z", deg, degrees=True).as_matrix()))
            w = v @ R.T + root
            score = root + R @ off[i - 1]
            rows.append(
                dict(
                    kind=i,
                    yaw=deg,
                    mesh=a["name"],
                    scale=a["scale"][0],
                    mode=mode,
                    guard_mm=radii[i] * 1000,
                    local_bbox_mm=(bbox * 1000).tolist(),
                    fit_mm=(fit[:3] * 1000).tolist(),
                    diam_mm=2000 * rad,
                    radial_max_mm=1000 * abs(norm(v - fit[:3]) - rad).max(),
                    fit_score_mm=norm(fit[:3] - off[i - 1]) * 1000,
                    root=root.tolist(),
                    score=score.tolist(),
                    bbox_score_mm=norm(root + R @ bbox - score) * 1000,
                    p1_mm=norm(root + R @ a["origin"] - score) * 1000,
                    world_aabb_bias_mm=1000 * norm((w.min(0) + w.max(0)) / 2 - score),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "assets.csv", index=False)
    print(
        df[
            [
                "kind",
                "yaw",
                "mode",
                "diam_mm",
                "guard_mm",
                "radial_max_mm",
                "fit_score_mm",
                "p1_mm",
                "world_aabb_bias_mm",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    audit()
