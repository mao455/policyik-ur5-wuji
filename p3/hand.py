from prepare import urdf, ET, vec, R


def transform(element):
    T = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        T[:3, :3] = R.from_euler("xyz", vec(origin.get("rpy", "0 0 0"))).as_matrix()
        T[:3, 3] = vec(origin.get("xyz", "0 0 0"))
    return T


import numpy as np, trimesh
from functools import lru_cache


@lru_cache(None)
def load(s):
    doc = ET.parse(urdf)
    side = ["right", "left"][s]
    mesh = {}
    for link in doc.findall("link"):
        name = link.get("name")
        if not name.startswith(side + "_finger"):
            continue
        c = link.find("collision")
        if c is None:
            continue
        m = c.find("geometry/mesh")
        tri = trimesh.load(urdf.parent / m.get("filename"))
        tri.vertices *= vec(m.get("scale", "1 1 1"))
        mesh[name] = tri.apply_transform(transform(c))
    joints = []
    for j in doc.findall("joint"):
        name = j.find("child").get("link")
        if name.startswith(side + "_finger"):
            a = j.find("axis")
            axis = vec(a.get("xyz")) if j.get("type") != "fixed" else np.zeros(3)
            lo = j.find("limit")
            joints.append(
                (
                    name,
                    j.find("parent").get("link"),
                    transform(j),
                    axis,
                    [float(lo.get("lower")), float(lo.get("upper"))]
                    if j.get("type") != "fixed"
                    else None,
                )
            )
    return mesh, joints


def shape(s, f, q):
    mesh, js = load(s)
    prefix = ["right", "left"][s]
    mats = {prefix + "_palm_link": np.eye(4)}
    result = {}
    ix = 0
    for name, parent, B, axis, bounds in js:
        if not name.startswith(prefix + "_finger" + str(f)):
            continue
        H = mats[parent] @ B
        if bounds is not None:
            H[:3, :3] = H[:3, :3] @ R.from_rotvec(axis * q[ix]).as_matrix()
            ix += 1
        mats[name] = H
        if name in mesh:
            result[name] = mesh[name].vertices @ H[:3, :3].T + H[:3, 3]
    return result


def summary(s, f, q):
    v = shape(s, f, q)
    tip = list(v.values())[-1]
    return np.round(1000 * np.r_[tip.mean(0), np.vstack(list(v.values()))[:, 0].max()], 1)


if __name__ == "__main__":
    print([(a, b, l) for a, b, _, _, l in load(0)[1][:7]])
    for s in range(2):
        for q in [
            [0.1, 0, 0, 0],
            [1.3, 0, 0, 0],
            [1.5, 0.3, 0.4, 0.4],
            [1.4, 0.6, 0.6, 0.5],
            [1.55, 0.85, 1, 0.7],
            [1.5, 0.2, 0.9, 0.7],
        ]:
            print(s, q, summary(s, 1, q))
        for q in [[0.9, 0, 0.6, 0.6], [1.3, 0, 0.4, 0.6], [1.5, 0, 0.7, 0.7], [1.3, 0, 1.2, 0.8]]:
            print(s, q, [summary(s, i, q) for i in [2, 3, 4]])
