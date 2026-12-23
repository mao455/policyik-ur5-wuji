from . import out, p1
import json, hashlib
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make():
    files = [
        *sorted(Path("p1").glob("*.py")),
        *[
            Path("p2") / (k + ".py")
            for k in [
                "__init__",
                "batch",
                "layout",
                "service",
                "vision",
                "run",
                "render",
                "report",
                "freeze",
            ]
        ],
        Path("artifacts/best.pt"),
        p1 / "lock.json",
        *[
            out / k
            for k in ["public.npz", "truth.npz", "splits.csv", "calibration.json", "cameras.json"]
        ],
    ]
    assert digest(Path("artifacts/best.pt")) == json.loads((p1 / "lock.json").read_text())["model"]
    return dict(
        hashes={str(x): digest(x) for x in files},
        primary="B vs A complete 107+45+45 unchanged P1 success and guard. All requests, localization rejects counted as failure.",
        extra="Bplus vs B, Aplus vs A use additional 8mm ranking threshold. D only diagnostic.",
        bootstrap="20000 layout resamples seed 32001",
        test=list(range(20, 84)),
        n=256,
    )


def check():
    assert make() == json.loads((out / "freeze.json").read_text())


if __name__ == "__main__":
    if not (out / "freeze.json").exists():
        assert not (out / "frames/80.npz").exists()
        with (out / "freeze.json").open("x") as f:
            json.dump(make(), f, indent=2)
    check()
    print("locked", digest(out / "freeze.json"))
