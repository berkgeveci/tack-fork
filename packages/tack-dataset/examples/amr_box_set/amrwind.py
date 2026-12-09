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

# Projection to points across box faces (steps 3 and 7), then contour and slice (step 4).
vorticity, w = timed(lambda: td.project(amr, "mag_vorticity", td.H1))
parts, b = timed(lambda: [td.project(box, "mag_vorticity", td.H1(box)) for box in boxes])
seams = int((vorticity.values.numpy()
             != np.concatenate([p.values.numpy() for p in parts])).sum())
print(f"  project to points across faces: {w[0]:.0f} / {w[1]:.0f} ms; box by box {b[0]:.0f} / "
      f"{b[1]:.0f} ms (first / warm), differing at {seams:,} of {len(vorticity.values):,} "
      f"points (the seams box by box leaves)", flush=True)
t = time.perf_counter()
grown = td.ghost_cells(amr, 1)
ghost_parts = [td.project(box, "mag_vorticity", td.H1(box)) for _, box in grown]
tack.sync()
print(f"  a ghost layer and its projection: {1e3 * (time.perf_counter() - t):.0f} ms", flush=True)
# Vorticity from the velocity (step 7): to the points across faces, gradients at the
# cells, flow quantities; box by box for comparison.
def vorticity_of(hierarchy):
    moved = hierarchy.with_field("u", td.project(hierarchy, "velocity", td.H1))
    moved = moved.with_field("grad_u", td.gradients(moved, "u"))
    return td.flow_quantities(moved, "grad_u").vorticity


omega, w = timed(lambda: vorticity_of(amr))
_, b = timed(lambda: [td.flow_quantities(box, td.gradients(
    box, td.project(box, "velocity", td.H1(box)))).vorticity for box in boxes])
print(f"  vorticity from velocity (project, gradients, flow_quantities): box set "
      f"{w[0]:.0f} / {w[1]:.0f} ms, box by box {b[0]:.0f} / {b[1]:.0f} ms (first / warm)",
      flush=True)
# Gradients at the points across faces (step 7): of the seam-free projection, scalar
# and the velocity's; box by box for comparison.
moved = amr.with_field("vp", vorticity).with_field(
    "u", td.project(amr, "velocity", td.H1))
_, w = timed(lambda: td.gradients(moved, "vp", at="points"))
mboxes = [box for _, box in moved]
_, b = timed(lambda: [td.gradients(box, "vp", at="points") for box in mboxes])
print(f"  gradients at the points (scalar): box set {w[0]:.0f} / {w[1]:.0f} ms, box by box "
      f"{b[0]:.0f} / {b[1]:.0f} ms (first / warm)", flush=True)
_, w = timed(lambda: td.flow_quantities(
    moved.with_field("grad_u", td.gradients(moved, "u", at="points")), "grad_u").vorticity)
print(f"  vorticity at the points (gradients, flow_quantities): box set {w[0]:.0f} / "
      f"{w[1]:.0f} ms (first / warm)", flush=True)
del moved, mboxes
amr = amr.with_field("vorticity", vorticity)
boxes = [box for _, box in amr]
data = amr.box_set([])
t = time.perf_counter()
chain = td.contour(amr.with_field("v2", td.project(amr, "mag_vorticity", td.H1)), "v2", 0.5,
                   fields=[])
tack.sync()
print(f"  cell data to surface (project, with_field, contour): "
      f"{1e3 * (time.perf_counter() - t):.0f} ms, {chain.num_cells:,} triangles", flush=True)
bounds = data.geometry.values
lo = np.min([b.positions()[0] for b in boxes], axis=0)
hi = np.max([b.positions()[-1] for b in boxes], axis=0)
middle = tuple((lo + hi) / 2)
for name, f in (
        ("contour", lambda d: td.contour(d, "vorticity", 0.5, fields=[])),
        ("slice", lambda d: td.slice_plane(d, middle, (0.0, 0.0, 1.0),
                                           fields=["mag_vorticity"]))):
    whole, w = timed(lambda: f(amr))
    parts, b = timed(lambda: [f(box) for box in boxes])
    count = sum(p.num_cells for p in parts)
    print(f"  {name}: box set {w[0]:.0f} / {w[1]:.0f} ms, box by box {b[0]:.0f} / {b[1]:.0f} ms "
          f"(first / warm); {whole.num_cells:,} triangles against {count:,}"
          f"{'' if whole.num_cells == count else ' DIFFERENT'}", flush=True)
