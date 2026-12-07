# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The box set (study) on AMR-Wind, the everyday filters: projection to points, contour,
slice, clip, surfaces, gradients at points, integrals; each over the box set and box by
box. `python box_set_amrwind2.py`; the AMReX reader from ~/Work/amrex-reader."""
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
path = os.environ.get("AMRWIND_PLOTFILE", os.path.expanduser("~/Data/amrwind/plt255900"))


def log(msg):
    gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    print(f"{msg}  [peak RSS {gib:.1f} GiB]", flush=True)


def timed(label, f, runs=2):
    times, out = [], None
    for _ in range(runs):
        t = time.perf_counter()
        try:
            out = f()
        except Exception as e:      # a study: report and go on
            log(f"  {label}: FAILED {type(e).__name__}: {str(e)[:200]}")
            return None
        tack.sync()
        times.append(time.perf_counter() - t)
    log(f"  {label}: " + ", ".join(f"{x * 1e3:.0f}" for x in times) + " ms")
    return out


def by_box(label, f):
    t = time.perf_counter()
    try:
        out = [f(b) for b in boxes]
    except Exception as e:
        log(f"  {label}, box by box: FAILED {type(e).__name__}: {str(e)[:200]}")
        return None
    tack.sync()
    log(f"  {label}, box by box: {(time.perf_counter() - t) * 1e3:.0f} ms")
    return out


amr = vtk_to_dataset(read_plotfile(path, fields=[F]), copy=False)
boxes = [b for _, b in amr]
bs = box_set(amr, [F])
log(f"{amr}: box set of {bs.num_cells} cells")

P = timed("project to points", lambda: td.project(bs, F, td.H1(bs)))
if P is not None:
    bs.fields["P"] = P
    ours = timed("contour of it at 0.5", lambda: td.contour(bs, "P", 0.5))
    if ours is not None:
        log(f"    {ours.num_cells} triangles")
    parts = by_box("project + contour at 0.5",
                   lambda b: td.contour(b, td.project(b, F, td.H1(b)), 0.5))
    if parts is not None:
        log(f"    {sum(p.num_cells for p in parts)} triangles box by box")
    del parts
timed("slice_plane z = 500", lambda: td.slice_plane(bs, (0, 0, 500.0), (0, 0, 1)))
by_box("slice_plane z = 500", lambda b: td.slice_plane(b, (0, 0, 500.0), (0, 0, 1)))
timed(f"clip by {F} at 0.5", lambda: td.clip(bs, td.project(bs, F, td.H1(bs)), 0.5), runs=1)
by_box(f"clip by {F} at 0.5", lambda b: td.clip(b, td.project(b, F, td.H1(b)), 0.5))
timed("integrate", lambda: td.integrate(bs, fields=[F]))
by_box("integrate", lambda b: td.integrate(b, fields=[F]))
timed("extract_surface", lambda: td.extract_surface(bs), runs=1)
by_box("extract_surface", lambda b: td.extract_surface(b))
if P is not None:
    timed("gradients of the points' values at points", lambda: td.gradients(bs, "P", at="points"),
          runs=1)
log("done")
