"""Projected native finger collision geometry at measured states, 20Hz. No scene replay."""

from .hand import shape
from .metrics import *
import imageio_ffmpeg as ff, cv2


def play(name, idx, label):
    a = np.load(root / f"{name}.npz")
    x = a["traj"][idx, 45:][2::3]
    b = pd.read_csv(root / f"{name}_results.csv").iloc[idx]
    initial = a["start"][idx]
    frames = min(len(x), b.tick + 1)
    rel = np.einsum("ij,ijk->ik", x[:, 59:62] - x[:, 52:55], rotation(x[:, 55:59]))
    out = root / "replay"
    out.mkdir(exist_ok=True)
    w = ff.write_frames(
        str(out / (label + ".mp4")),
        (1040, 640),
        fps=20,
        codec="libx264",
        pix_fmt_in="rgb24",
        output_params=["-crf", "18"],
    )
    w.send(None)
    colors = [(38, 107, 202), (0, 157, 161), (55, 176, 120), (144, 151, 166), (161, 169, 187)]
    scale = 2030
    goal = initial + [b.dx, 0, 0]
    origin = (initial + goal) * 0.5
    u = np.array([0.89, -0.456, 0])
    v = np.array([0.18, 0.35, -0.918])
    basis = np.array([u, v])

    def screen(p):
        return np.round((p - origin) @ basis.T * scale + [516, 434]).astype(np.int32)

    for j, z in enumerate(x[:frames]):
        img = np.full((640, 1040, 3), 248, np.uint8)

        def text(s, x, y, r=0.63, c=(23, 46, 67)):
            cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, r, c, 1, cv2.LINE_AA)

        stage = STAGES[np.searchsorted(CUT, j, side="right")]
        time = (j + 1) / 20
        lift = (z[61] - initial[2]) * 1000
        slip = norm(rel[j] - rel[CUT[3] - 1]) * 1e3 if j >= CUT[3] - 1 else None
        for t in np.arange(-0.35, 0.36, 0.05):
            for vec in [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]:
                pt = origin + [0, 0, 0.75 - origin[2]] + t * vec
                y = np.roll(vec[:2], 1)
                cv2.line(
                    img,
                    screen(pt + np.r_[y * 0.4, 0]),
                    screen(pt - np.r_[y * 0.4, 0]),
                    (225, 229, 235),
                    1,
                    cv2.LINE_AA,
                )
        cv2.arrowedLine(
            img, screen(initial), screen(goal), (55, 64, 100), 2, cv2.LINE_AA, tipLength=0.06
        )
        cv2.circle(img, screen(goal + [0, 0, 0.082]), 43, (109, 120, 142), 1, cv2.LINE_AA)
        R = rotation(z[55:59])
        items = []
        for f in range(1, 6):
            for pts in shape(b.side, f, z[8 + 4 * f : 12 + 4 * f]).values():
                world = pts @ R.T + z[52:55]
                items.append((world.mean(0) @ np.cross(u, v), screen(world), colors[f - 1]))
        items.append((z[59:62] @ np.cross(u, v), None, (235, 135, 24)))
        for dep, p, color in sorted(items, key=lambda t: t[0], reverse=True):
            if p is None:
                cv2.circle(img, screen(z[59:62]), 43, color, -1, cv2.LINE_AA)
                cv2.circle(img, screen(z[59:62]), 43, (156, 75, 8), 2, cv2.LINE_AA)
                dots = rotation(z[62:66])
                for m in dots:
                    cv2.circle(img, screen(z[59:62] + 0.016 * m), 3, (255, 216, 149), -1, cv2.LINE_AA)
            else:
                hull = cv2.convexHull(p)
                cv2.fillConvexPoly(img, hull, color, cv2.LINE_AA)
                cv2.polylines(img, [hull], True, (31, 68, 94), 1, cv2.LINE_AA)
        # Always show center path even when hidden by hand.
        path = screen(x[max(j - 60, 0) : j + 1, 59:62])
        cv2.polylines(img, [path], False, (185, 70, 13), 2, cv2.LINE_AA)
        cv2.circle(img, screen(z[59:62]), 4, (100, 41, 8), -1)
        img[:94] = (18, 43, 67)
        img[538:] = (226, 235, 243)
        text(
            f"P3   /   {name}  #{idx}      {b.method}    {'LEFT' if b.side else 'RIGHT'}    {b.group} {b.j}   C8[{b.angle_id}]     X {b.dx * 1000:+.0f} mm",
            26,
            37,
            0.79,
            (240, 246, 255),
        )
        text(
            f"{time:05.2f} s     {stage.upper()}      PhysX 60 Hz   /   measured hand FK 20 Hz",
            26,
            75,
            0.63,
            (140, 215, 224),
        )
        text(f"LIFT    {lift:6.1f} mm", 28, 577, 0.71)
        text("SLIP    " + (f"{slip:5.1f} mm" if slip is not None else "--"), 325, 577, 0.71)
        text(f"PEAK LINK    {z[77:].max():5.2f} N", 610, 577, 0.71)
        text(
            f"Ball dX   {(z[59] - initial[0]) * 1000:+6.1f} mm       XY error   {norm(z[59:61] - goal[:2]) * 1000:6.1f} mm       Outcome    {b.reason}",
            28,
            616,
            0.63,
        )
        if j in (CUT[3] - 1, frames - 1):
            cv2.imwrite(str(out / f"{label}_{j}.jpg"), img[:, :, ::-1])
        w.send(img)
    w.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        play(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    else:
        d = pd.read_csv(root / "test_results.csv")
        a = d[d.success & (d.rule == "C8") & (d.method == "IK")].iloc[0]
        play("test", int(a.row), "reference_success")
        failed = d[~d.success]
        why = failed.reason.value_counts().index[0]
        a = failed[failed.reason == why].sort_values("tick").iloc[-1]
        play("test", int(a.row), "typical_failure")
        for group in ("yaw", "local"):
            name = group + "32"
            d = pd.read_csv(root / f"{name}_results.csv")
            for _, g in d[d.reached].groupby(["id", "dir"]):
                if g.success.nunique() == 2:
                    for b in (True, False):
                        play(
                            name, int(g[g.success == b].row.iloc[0]), group + ("_win" if b else "_loss")
                        )
                    break
            p = pd.read_csv(root / f"{name}_prefix.csv")
            m = p[p.different & p.held & (p.end_rel < 1)]
            if len(m):
                v = m.iloc[0]
                for b in d[(d.id == v.id) & (d.j == v.j)].itertuples():
                    play(name, b.row, group + ("_forward" if b.dir == 1 else "_reverse"))
