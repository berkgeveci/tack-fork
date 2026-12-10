import time, numpy as np, tack
from tack import arrays
from tack.dataset.box_set import _FabCells
plain = tack.array(np.zeros(32**3, np.float32))
fab = _FabCells(tack.array(np.zeros(34**3, np.float32)), 32, 32, 32, 1)
for name, v in (("stored array", plain), ("FAB-held (_FabCells)", fab)):
    t = time.perf_counter()
    for _ in range(31196):
        arrays._revision(v)
    print(f"  {name}: {1e3 * (time.perf_counter() - t):.0f} ms for 31,196 revisions (2 fields x 15,598 boxes)")
