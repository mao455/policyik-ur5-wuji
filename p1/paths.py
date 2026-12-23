"""P1_OUT allows fresh runs without touching any archived run."""

from pathlib import Path
import os

out = Path(os.environ.get("P1_OUT", "outputs/p1"))
out.mkdir(parents=True, exist_ok=True)
