# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Filters that read a box set's geometry on AMR-Wind (study): gradients at points,
cell_quality, clip. `python amrwind_geometry.py`."""
import os
import resource
import sys
import time

sys.path.insert(0, os.path.expanduser("~/Work/amrex-reader"))
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile

import tack
import tack.dataset as td
from tack.dataset.box_set import box_set
from tack.interop.vtk import vtk_to_dataset

F = "mag_vorticity"


def timed(label, f, runs=2):
    for run in range(runs):
        t = time.perf_counter()
        f()
        tack.sync()
        gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
        print(f"  {label}, call {run + 1}: {(time.perf_counter() - t) * 1e3:.0f} ms "
              f"[peak RSS {gib:.1f} GiB]", flush=True)


amr = vtk_to_dataset(read_plotfile(os.path.expanduser("~/Data/amrwind/plt255900"), fields=[F]),
                     copy=False)
bs = box_set(amr, [F])
bs.fields["P"] = td.project(bs, F, td.H1(bs))
timed("gradients at points", lambda: td.gradients(bs, "P", at="points"))
timed("cell_quality", lambda: td.cell_quality(bs))
timed("clip at 0.5", lambda: td.clip(bs, "P", 0.5))
