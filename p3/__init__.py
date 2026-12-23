import os
from pathlib import Path

root = Path(os.getenv("P3_OUT", "outputs/p3")).resolve()
root.mkdir(parents=True, exist_ok=True)
