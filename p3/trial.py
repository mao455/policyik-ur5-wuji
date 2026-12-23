from .scene import Lab
from . import root
from p1.cap_arm import *
from p1.guard import Guard
import pandas as pd, itertools


def handpose(s, level):
    pose = np.zeros((len(s), 20))
    pose[:, :12] = [1.56, -0.105, -0.16, -0.437, 0.66, 0.20, 0.34, 0.26, 0.81, -0.02, 0.22, 0.16]
    pose[:, 5] *= 1 - 2 * s
    pose[:, 9] *= 1 - 2 * s
    pose[:, 1] += 0.086 * level
    pose[:, 4] += 0.195 * level
    pose[:, 8] += 0.185 * level
    return pose


def objs(c):
    v = np.full((len(c), 5, 3), 9.0)
    v[:, 3] = c
    return v


def near(lab, x, key):
    # All start high enough for free fall, centered on the nominal table location.
    s = x.side.values.astype(int)
    c = np.c_[0.25 * (1 - 2 * s), np.full(len(s), 0.015), np.full(len(s), 0.7743)]
    if key == "repeat":
        c[:, :2] += np.array([[0.0, 0.0], [0.001, 0.0015], [-0.001, -0.0015]])[
            (np.arange(len(s)) // 2) % 3
        ]
    guess = c.copy()
    guess[:, 2] = 0.769
    R = orientation(np.zeros(len(s)))
    K = np.c_[x.x, x.y * (1 - 2 * s), x.z] / 1000.0
    pos = guess - (R @ K[:, :, None])[:, :, 0]
    sol = solve(home[s], s, pos + [0, 0, 0.045], R, 60)
    openq = handpose(s, 0.0)
    if key == "recheck":
        openq[:, 1:3] = [-0.032, -0.405]
    lab.initial(s, sol, c, openq)
    start = lab.settled.clone()
    T = lab.tensor
    g = Guard(lab, objs(guess))
    # Target contact only with moving thumb, index and middle. Keep all other geometry.
    allowed = (
        (g.g == 7)
        & (torch.arange(len(g.g), device="cuda") >= 20)
        & (torch.arange(len(g.g), device="cuda") < 50)
    )
    stop = lab.s * 0
    data = []
    q = sol.copy()
    shape0 = T(openq)
    shape1 = T(handpose(s, x.level.values))
    last = T(sol)
    for tick in range(105):
        h = max(0, 1 - (tick + 1) / 18) * 0.045 + np.clip((tick - 47) / 24, 0, 1) * 0.082
        q = solve(q, s, pos + [0, 0, h], R, 6)
        target = T(q)
        finger = shape0 + (shape1 - shape0) * np.clip((tick - 19) / 20, 0, 1)
        cmd = last + (target - last).clamp(-0.04, 0.04)
        gaps = g.check(cmd)
        points = g.points(cmd)
        gaps[:, 2] = (
            ((points - T(guess)[:, None]).norm(dim=2) - g.radius - 0.022361)
            .masked_fill(allowed, 10)
            .amin(1)
        )
        bad = gaps.amin(1) < 0.005
        stop[(stop == 0) & bad] = 1
        z = torch.where((stop > 0)[:, None], lab.q, cmd)
        fg = torch.where((stop > 0)[:, None], lab.h, finger)
        lab.tick(z, fg)
        last = z
        tr = lab.last
        fail = (
            (tr[:, :, 6:12].abs().amax((1, 2)) > 1.16)
            | (tr[:, :, 32:52].abs().amax((1, 2)) > 4.5)
            | (tr[:, :, 76].amax(1) > 0.005)
        )
        stop[(stop == 0) & fail] = 2
        illegal = (
            tr[:, :, 77:]
            .masked_fill(~((lab.contact_ix[lab.s] == 0) | (lab.contact_ix[lab.s] > 3))[:, None], 0)
            .amax((1, 2))
            > 0.01
        )
        stop[(stop == 0) & illegal] = 3
        data.append(torch.cat([z, fg, stop[:, None], gaps], 1))
    raw = torch.cat(lab.raw, 1).cpu().numpy()
    ctrl = torch.stack(data, 1).cpu().numpy()
    np.savez(root / (key + ".npz"), traj=raw, control=ctrl, start=start.cpu().numpy(), side=s)
    x["stop"] = stop.cpu().numpy()
    x["start_x"] = start[:, 0].cpu().numpy()
    x["push"] = norm(raw[:, 45 + 47 * 3 - 1, 59:61] - start[:, :2].cpu().numpy()) * 1000
    x["height"] = (raw[:, -1, 61] - start[:, 2].cpu().numpy()) * 1e3
    x["max_h"] = (raw[:, 45:, 61].max(1) - start[:, 2].cpu().numpy()) * 1e3
    x["speed"] = abs(raw[:, :, 6:12]).max((1, 2))
    x["hv"] = abs(raw[:, :, 32:52]).max((1, 2))
    x["force"] = raw[:, :, 77:].max((1, 2))
    for i in (1, 2, 3):
        force = np.where(lab.contact_ix[lab.s].cpu().numpy()[:, None] == i, raw[:, :, 77:], 0).max(2)
        x["f" + str(i)] = force[:, -60:].mean(1)
        x["max" + str(i)] = force.max(1)
    x.to_csv(root / (key + ".csv"), index=False)
    print(x.groupby(["side", "stop"]).height.agg(["size", "max", "median"]))
    print(x.sort_values("height").tail(7).to_string(index=False))


def run(mode):
    if mode == "recheck":
        x = pd.DataFrame(
            itertools.product([80, 81, 82], [20, 22], [120, 121], [1.34, 1.48], [0, 1]),
            columns=["x", "y", "z", "level", "side"],
        )
        near(Lab(len(x)), x, mode)
    elif mode == "repeat":
        x = pd.DataFrame(
            [[81, 21, 121, 1.34, i % 2] for i in range(12)], columns=["x", "y", "z", "level", "side"]
        )
        near(Lab(len(x)), x, mode)
    elif mode.startswith("near"):
        x = pd.DataFrame(
            itertools.product([82, 84, 86], [19, 23], [118, 121, 124], [0.85, 1.0, 1.15], [0, 1]),
            columns=["x", "y", "z", "level", "side"],
        )
        if mode == "near2":
            x = pd.DataFrame(
                itertools.product([78, 80, 82], [19, 23], [120, 124], [1.22, 1.34, 1.46], [0, 1]),
                columns=x.columns,
            )
        near(Lab(len(x)), x, mode)
    else:
        from .engine import execute

        execute(mode)
