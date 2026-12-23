"""World frame excludes clone origin. Only public scene estimates enter this module."""

from pathlib import Path
import json, math, time, hashlib
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import torch
from core import Memory
from controller import Controller

from .paths import out

cal = json.loads((out / "calibration.json").read_text())
meta = json.loads(Path("data/robot.json").read_text())
anchors = np.array([[0.5, -0.43, 0.75], [-0.5, -0.43, 0.75]])
B = Rot.from_euler("z", 90, degrees=True).as_matrix()
A = np.array(meta["chain"])
limits = np.array(meta["limits"])
home = np.array(meta["home"])
D = np.array([a["d"] for a in cal["hands"]])
obj = cal["objects"]
radii = np.array([a["radius"] for a in obj])
extent = np.array([a["extent"] for a in obj])
balls = np.array([a["balls"] for a in cal["hands"]])
groups = balls[0, :, 0].astype(int)
assert np.array_equal(groups, balls[1, :, 0])
BASE = np.array([1, 0, 0, 0])


def quat(R):
    return np.roll(Rot.from_matrix(R).as_quat(), 1, -1)


def rotation(q):
    x = np.asarray(q, dtype=float)
    if (
        x.shape[-1] != 4
        or not np.isfinite(x).all()
        or (abs(np.linalg.norm(x, axis=-1) - 1) > 0.001).any()
    ):
        raise ValueError("invalid wxyz")
    return Rot.from_quat(np.roll(x, -1, -1)).as_matrix()


def frame(p, R):
    return np.column_stack((p, quat(R)))


def to_local(world, s):
    return frame((world[:, :3] - anchors[s]) @ B, B.T @ rotation(world[:, 3:]))


def world_frame(local, s):
    return frame(local[:, :3] @ B.T + anchors[s], B @ rotation(local[:, 3:]))


def orientation(deg):
    a = np.radians(np.atleast_1d(deg))
    z = np.stack((np.sin(a), np.cos(a), np.zeros_like(a)), 1)
    x = np.broadcast_to([0.0, 0.0, -1.0], z.shape)
    return np.stack((x, np.cross(z, x), z), 2)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def fk(q, s):
    n = len(q)
    T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    T[:, :3, 3] = anchors[s]
    T[:, :3, :3] = B @ Rot.from_euler("z", np.pi).as_matrix()
    frames = [T]
    T = T.copy()
    T[:, :3, :3] = B
    axes = []
    for i in range(6):
        T = T @ A[s, i]
        c = np.cos(q[:, i, None])
        sn = np.sin(q[:, i, None])
        x, y = T[:, :3, 0].copy(), T[:, :3, 1].copy()
        T[:, :3, 0] = x * c + y * sn
        T[:, :3, 1] = y * c - x * sn
        frames.append(T)
    frames.append(T @ A[s, 6])
    return np.stack(frames, 1)


def jac(F):
    R = F[:, 1:7, :3, 2]
    return np.concatenate((np.cross(R, F[:, 7:8, :3, 3] - F[:, 1:7, :3, 3]), R), 2).transpose(0, 2, 1)


def solve(q, s, p, R, n=24):
    q = q.copy()
    for _ in range(n):
        F = fk(q, s)
        y = F[:, 7]
        e = np.column_stack(
            [p - y[:, :3, 3], Rot.from_matrix(R @ y[:, :3, :3].transpose(0, 2, 1)).as_rotvec()]
        )
        if norm(e).max() < 1e-6:
            break
        J = jac(F)
        JT = J.transpose(0, 2, 1)
        step = np.linalg.solve(JT @ J + 0.0004 * np.eye(6), JT @ e[:, :, None])[:, :, 0]
        q = np.clip(
            q + step / np.maximum(1, abs(step).max(1, keepdims=True) / 0.36),
            limits[s, :, 0] + 0.001,
            limits[s, :, 1] - 0.001,
        )
    return q


def clouds(F, s):
    a = balls[s]
    f = F[:, groups]
    return (f[:, :, :3, :3] @ a[:, :, 1:4, None]).squeeze(3) + f[:, :, :3, 3], a[:, :, 4]


def box_dist(v, h):
    a = abs(v) - h
    return norm(a.clip(min=0)) + np.minimum(a.max(-1), 0)


def clearance(F, s, scene, hand_only=False):
    pts, rad = clouds(F, s)
    use = groups >= (7 if hand_only else 3)
    pts = pts[:, use]
    rad = rad[:, use]
    floor = (pts[:, :, 2] - 0.75 - rad).min(1)
    box = (box_dist(pts - scene[:, 0:1], extent[0]) - rad).min(1)
    sph = (norm(pts[:, :, None] - scene[:, None, 1:]) - rad[:, :, None] - radii[None, None, 1:]).min(
        (1, 2)
    )
    return np.minimum(np.minimum(floor, box), sph)


def static_test():
    s = np.array([0])
    pos = np.array([[0.25, -0.05, 0.95]])
    q = home[:1].copy()
    for th in range(51):
        r = orientation(th)
        q = solve(q, s, pos, r, 60)
        if th in (0, 40, 50):
            p = q.copy()
            for d in np.arange(0.05, 1.001, 0.05):
                p = solve(p, s, pos, Rot.from_euler("x", d, degrees=True).as_matrix() @ r, 20)
            print(th, "max deg", np.rad2deg(abs(p - q)).max(), "err", norm(fk(q, s)[:, 7, :3, 3] - pos))


if __name__ == "__main__":
    static_test()
