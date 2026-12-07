# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Contour and slice of AMR-Wind's box set by flying edges over its stacked groups
(study), against the same filters box by box. `python box_set_cut_amrwind.py`."""
import os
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

F = "mag_vorticity"


def timed(label, f, runs=2):
    out = None
    for run in range(runs):
        t = time.perf_counter()
        out = f()
        tack.sync()
        print(f"  {label}, call {run + 1}: {(time.perf_counter() - t) * 1e3:.0f} ms", flush=True)
    return out


amr = vtk_to_dataset(read_plotfile(os.path.expanduser("~/Data/amrwind/plt255900"), fields=[F]),
                     copy=False)
boxes = [b for _, b in amr]
lo = np.min([b.positions()[0] for b in boxes], axis=0)
hi = np.max([b.positions()[-1] for b in boxes], axis=0)
middle = tuple(float(v) for v in (lo + hi) / 2)
print(f"domain {lo} to {hi}; slices through {middle}", flush=True)
bs = box_set(amr, [F])
bs.fields["P"] = td.project(bs, F, td.H1(bs))
surface = timed("contour of P at 0.5, box set", lambda: td.contour(bs, "P", 0.5))
cut = timed("slice_plane z through the middle, box set",
            lambda: td.slice_plane(bs, middle, (0, 0, 1)))
print(f"  box set: contour {surface.num_cells} triangles, slice {cut.num_cells} triangles",
      flush=True)
t = time.perf_counter()
parts = [td.contour(b, td.project(b, F, td.H1(b)), 0.5) for b in boxes]
tack.sync()
print(f"  project + contour, box by box: {(time.perf_counter() - t) * 1e3:.0f} ms, "
      f"{sum(p.num_cells for p in parts)} triangles", flush=True)
del parts
t = time.perf_counter()
parts = [td.slice_plane(b, middle, (0, 0, 1)) for b in boxes]
tack.sync()
print(f"  slice_plane, box by box: {(time.perf_counter() - t) * 1e3:.0f} ms, "
      f"{sum(p.num_cells for p in parts)} triangles", flush=True)
