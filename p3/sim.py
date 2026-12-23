import os, sys, traceback, time
from . import root
from isaaclab.app import AppLauncher

mode = sys.argv[1]
app = AppLauncher(headless=True, enable_cameras=mode.startswith("rgb"))
try:
    from .scene import *

    if mode == "smoke":
        lab = Lab(4)
        s = np.arange(4) % 2
        lab.initial(s, home[s], np.c_[0.25 * (1 - 2 * s), np.zeros(4), np.full(4, 0.7743)])
        print("max robot contacts", lab.cf.max(), lab.last.shape)
    elif mode == "rgbclutter":
        from .clutter import run

        run()
    elif mode.startswith("rgb"):
        from .capture import render

        render(mode)
    else:
        from .trial import run

        run(mode)
    torch.cuda.synchronize()
    print("complete", mode)
except BaseException:
    traceback.print_exc()
    os._exit(1)
os._exit(0)
