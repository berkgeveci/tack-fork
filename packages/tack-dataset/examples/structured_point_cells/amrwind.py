# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Projection of AMR-Wind's cell field to points over a box set, by arithmetic (study),
each call in a process of its own so its memory is its own: `python amrwind.py`."""
import os
import resource
import sys
import time

sys.path.insert(0, os.path.expanduser("~/Work/amrex-reader"))
from amrex_reader import read_plotfile  # noqa: E402
import vtkmodules.vtkCommonDataModel  # noqa: E402,F401

import tack  # noqa: E402
import tack.dataset as td  # noqa: E402
from tack.dataset.box_set import box_set  # noqa: E402
from tack.interop.vtk import vtk_to_dataset  # noqa: E402

F = "mag_vorticity"
amr = vtk_to_dataset(read_plotfile(os.path.expanduser("~/Data/amrwind/plt255900"), fields=[F]),
                     copy=False)
bs = box_set(amr, [F])
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
for run in range(3):
    t = time.perf_counter()
    P = td.project(bs, F, td.H1(bs))
    tack.sync()
    gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    print(f"project to points, run {run + 1}: {(time.perf_counter() - t) * 1e3:.0f} ms "
          f"[peak RSS {gib:.1f} GiB, {before:.1f} before]", flush=True)
