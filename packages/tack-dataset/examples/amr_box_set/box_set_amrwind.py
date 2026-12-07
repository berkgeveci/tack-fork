# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The box set (study) on AMR-Wind: filters over every box at once against the same
filters box by box. `python box_set_amrwind.py [cpu|metal]`; the AMReX reader from
~/Work/amrex-reader, the plotfile from AMRWIND_PLOTFILE."""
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
device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
tack.set_default_device(device)
path = os.environ.get("AMRWIND_PLOTFILE", os.path.expanduser("~/Data/amrwind/plt255900"))


def log(msg):
    print(msg, flush=True)


def timed(label, f, runs=2):
    times, out = [], None
    for _ in range(runs):
        t = time.perf_counter(); out = f(); tack.sync(); times.append(time.perf_counter() - t)
    log(f"  {label}: " + ", ".join(f"{x * 1e3:.0f}" for x in times) + " ms")
    return out


vtk_amr = read_plotfile(path, fields=[F])
amr = (vtk_to_dataset(vtk_amr, dtype=tack.f32) if device == "metal"
       else vtk_to_dataset(vtk_amr, copy=False))
log(f"{device}: {amr}")
bs = timed("box_set(amr)", lambda: box_set(amr, [F]))
log(f"  {bs.num_cells} cells, {bs.num_points} points, {len(bs.topology.groups())} groups")
t = timed("threshold [0.5, inf), box set", lambda: td.threshold(bs, F, 0.5, 1e30))
q = timed("cell_quality, box set", lambda: td.cell_quality(bs))
boxes = [b for _, b in amr]
start = time.perf_counter()
parts = [td.threshold(b, F, 0.5, 1e30) for b in boxes]
tack.sync()
log(f"  threshold [0.5, inf), box by box: {(time.perf_counter() - start) * 1e3:.0f} ms")
log(f"  threshold cells: {t.num_cells} box set, {sum(p.num_cells for p in parts)} box by box")
del parts
start = time.perf_counter()
qs = [td.cell_quality(b) for b in boxes]
tack.sync()
log(f"  cell_quality, box by box: {(time.perf_counter() - start) * 1e3:.0f} ms")
a = q.values.numpy() if hasattr(q, "values") else None
b = np.concatenate([x.values.numpy() for x in qs]) if a is not None else None
log(f"  cell_quality the same bits in order: {a is not None and np.array_equal(a, b)}")
