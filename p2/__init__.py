"""Independent P2 research, leaving all P1/P0 artifacts untouched."""

import os
from pathlib import Path

out = Path(os.environ.get("P2_OUT", "outputs/p2")).resolve()
p1 = Path("outputs/p1").resolve()
assert p1 != out and p1 not in out.parents
out.mkdir(exist_ok=True, parents=True)
os.environ["P1_OUT"] = str(out)
bench = Path("../bench/data/Bench2Dex").resolve()
import shutil

if not (out / "calibration.json").exists():
    shutil.copyfile(p1 / "calibration.json", out / "calibration.json")
assert (out / "calibration.json").read_bytes() == (p1 / "calibration.json").read_bytes()
