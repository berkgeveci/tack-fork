# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Gradients at points by arithmetic (study) against the corner and link path: AMR-Wind's
box set (its cell field projected to points) and a 256^3 image. `python
amrwind_gradients.py`."""
import importlib
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Work/amrex-reader"))
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile

import tack
import tack.dataset as td
from tack.dataset.box_set import box_set
from tack.interop.vtk import vtk_to_dataset

G = importlib.import_module("tack.dataset.algorithms.gradients")
F = "mag_vorticity"


def timed(label, data, name, runs=2):
    out = None
    for run in range(runs):
        t = time.perf_counter()
        out = td.gradients(data, name, at="points").values
        tack.sync()
        gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
        print(f"  {label}, call {run + 1}: {(time.perf_counter() - t) * 1e3:.0f} ms "
              f"[peak RSS {gib:.1f} GiB]", flush=True)
    return out


grid = td.uniform_grid((257, 257, 257), dtype=tack.f64)
grid.fields["p"] = td.Field(td.H1(grid), tack.array(np.random.default_rng(0).random(grid.num_points)))
a = timed("256^3 image, arithmetic", grid, "p").numpy()
G._grid_corners = (lambda keep: (lambda data, field: False))(G._grid_corners)
b = timed("256^3 image, corners and links", grid, "p").numpy()
print(f"  the same bits: {np.array_equal(a.view(np.uint8), b.view(np.uint8))}", flush=True)
importlib.reload(G)          # the arithmetic path again, for AMR-Wind
del a, b, grid

amr = vtk_to_dataset(read_plotfile(os.path.expanduser("~/Data/amrwind/plt255900"), fields=[F]),
                     copy=False)
bs = box_set(amr, [F])
bs.fields["P"] = td.project(bs, F, td.H1(bs))
timed("AMR-Wind box set, arithmetic", bs, "P")
