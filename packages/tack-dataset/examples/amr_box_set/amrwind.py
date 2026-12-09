# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The filters that take an AMR hierarchy, over AMR-Wind's box set against box by box:
the times of each (first call and a warm one) and that the two agree.
`python amrwind.py [cpu|metal]`; reads the plotfile with the AMReX reader."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Work/amrex-reader"))
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile

import tack
import tack.dataset as td
from tack.interop.vtk import vtk_to_dataset

tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
amr = vtk_to_dataset(read_plotfile(os.path.expanduser("~/Data/amrwind/plt255900"),
                                   fields=["mag_vorticity", "velocity"]), copy=True)
boxes = [box for _, box in amr]
print(f"{amr}; {sum(b.num_cells for b in boxes):,} cells", flush=True)


def timed(f, runs=2):
    out, times = None, []
    for _ in range(runs):
        t = time.perf_counter()
        out = f()
        tack.sync()
        times.append(1e3 * (time.perf_counter() - t))
    return out, times


t = time.perf_counter()
amr.box_set()
print(f"  box set, first: {1e3 * (time.perf_counter() - t):.0f} ms", flush=True)
cases = {
    "threshold": (lambda d: td.threshold(d, "mag_vorticity", 0.5, 1e9),
                  lambda o: o.num_cells),
    "magnitude": (lambda d: td.magnitude(d, "velocity"), lambda o: len(o.values)),
    "cell_centers": (lambda d: td.cell_centers(d), lambda o: len(o.values)),
}
for name, (f, size) in cases.items():
    whole, w = timed(lambda: f(amr))
    parts, b = timed(lambda: [f(box) for box in boxes])
    same = size(whole) == sum(size(p) for p in parts)
    if name != "threshold":
        same = same and np.array_equal(whole.values.numpy(),
                                       np.concatenate([p.values.numpy() for p in parts]))
    print(f"  {name}: box set {w[0]:.0f} / {w[1]:.0f} ms, box by box {b[0]:.0f} / {b[1]:.0f} ms "
          f"(first / warm); {'the same' if same else 'DIFFERENT'}", flush=True)

speed = td.magnitude(amr, "velocity")
t = time.perf_counter()
moved = amr.with_field("speed", speed)
print(f"  with_field on {len(boxes):,} boxes: {1e3 * (time.perf_counter() - t):.0f} ms", flush=True)
kept, w = timed(lambda: td.threshold(amr, "mag_vorticity", 0.5, 1e9, level_field=True))
print(f"  threshold with level_field: {w[0]:.0f} / {w[1]:.0f} ms (first / warm), levels "
      f"{sorted(set(kept.fields['level'].values.numpy().tolist()))}", flush=True)
