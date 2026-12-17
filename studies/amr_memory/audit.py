"""One filter on AMR-Wind (4 ranks by space, five f32 fields), measured per rank: the
peak it allocates (Tack's count), what it leaves allocated, what it leaves cached on
the hierarchy (by attribute, NumPy and Tack), its output's size, its time.
``mpiexec -n 4 python audit.py FILTER`` prints one JSON line on rank 0."""
import gc
import json
import os
import sys
import time

import numpy as np
from mpi4py import MPI

import tack
import tack.dataset as td
from tack import communication as tc
from tack.io.amrex import read_plotfile

sys.path.insert(0, os.path.dirname(__file__))
from held import held

comm = MPI.COMM_WORLD
world = tc.World(comm)
name = sys.argv[1]
amr = read_plotfile(os.environ.get("WIND", "/Volumes/T7/data/plt255900"),
                    ["velocity", "temperature", "q_criterion"],
                    world=world, partition="space", dtype=tack.f32)
c = (937.5, 761.71875, 468.75)
rng = np.random.default_rng(comm.rank)
lo, hi = np.zeros(3), np.array([1875.0, 1523.4375, 937.5])
seeds = (lo + rng.random((250, 3)) * (hi - lo) * [1, 1, 0.5]).astype(np.float32)
points = (lo + rng.random((100_000, 3)) * (hi - lo)).astype(np.float32)
grid = td.uniform_grid((128, 104, 64), origin=(0.0, 0.0, 0.0),
                       spacing=tuple(float(h / (n - 1)) for h, n in zip(hi, (128, 104, 64))))
setup = {}
if name == "update_ghosts":
    setup["grown"] = td.ghost_cells(amr)
if name in ("gradients", "flow_quantities"):
    # A cell field's gradient is zero in each cell: velocity on the points.
    amr = amr.with_field("vp", td.project(amr, "velocity", td.H1))
if name == "flow_quantities":
    amr = amr.with_field("g", td.gradients(amr, "vp"))
FILTERS = {
    "box_set": lambda: amr.box_set(),
    "advect": lambda: td.advect(amr, "velocity", seeds, 1.0, 200),
    "streamlines": lambda: td.streamlines(amr, "velocity", seeds, 1.0, 200),
    "average_down": lambda: td.average_down(amr, "temperature"),
    "cell_centers": lambda: td.cell_centers(amr),
    "cell_geometry": lambda: td.cell_geometry(amr),
    "cell_quality": lambda: td.cell_quality(amr),
    "clip": lambda: td.clip(amr, td.Plane(c, (1, 0, 0))),
    "contour": lambda: td.contour(amr, "q_criterion", 5.0),
    "cross": lambda: td.cross(amr, "velocity", "velocity"),
    "dot": lambda: td.dot(amr, "velocity", "velocity"),
    "entropy": lambda: td.entropy(amr, "temperature"),
    "extract_cells": lambda: td.extract_cells(amr, np.arange(1000)),
    "extract_geometry": lambda: td.extract_geometry(amr, td.Sphere(c, 300.0)),
    "extract_points": lambda: td.extract_points(amr, td.Sphere(c, 300.0)),
    "extract_surface": lambda: td.extract_surface(amr),
    "finite_differences": lambda: td.finite_differences(amr, "temperature"),
    "flow_quantities": lambda: td.flow_quantities(amr, "g"),
    "ghost_cells": lambda: td.ghost_cells(amr),
    "gradients": lambda: td.gradients(amr, "vp"),
    "implicit_values": lambda: td.implicit_values(amr, td.Sphere(c, 300.0)),
    "integrate": lambda: td.integrate(amr),
    "isovolume": lambda: td.isovolume(amr, td.Sphere(c, 300.0), -1.0e30, 0.0),
    "log_values": lambda: td.log_values(amr, "temperature"),
    "magnitude": lambda: td.magnitude(amr, "velocity"),
    "mask": lambda: td.mask(amr, 10),
    "mask_points": lambda: td.mask_points(amr, 10),
    "point_elevation": lambda: td.point_elevation(amr),
    "probe": lambda: td.probe(amr, points),
    "project": lambda: td.project(amr, "temperature", td.H1),
    "slice": lambda: td.slice(amr, td.Plane(c, (0, 0, 1))),
    "slice_plane": lambda: td.slice_plane(amr, c, (0, 0, 1)),
    "statistics": lambda: td.statistics(amr, "temperature"),
    "subdivide": lambda: td.subdivide(amr),
    "tetrahedralize": lambda: td.tetrahedralize(amr),
    "threshold": lambda: td.threshold(amr, "q_criterion", 5.0, 1.0e9),
    "update_ghosts": lambda: td.update_ghosts(setup["grown"], "temperature"),
    "values_at_centers": lambda: td.values_at_centers(amr, "temperature"),
    "voxelize": lambda: td.voxelize(amr, grid),
}


def total(parts):
    return sum(parts.values())


gc.collect()
before = held(amr)
live0 = tack.memory_info().live
tack.reset_peak_memory()
tracing = bool(os.environ.get("TRACE"))
if tracing:
    import trace as tracer
    tracer.start()
t = time.perf_counter()
error = None
try:
    out = FILTERS[name]()
except Exception as e:                                  # reported, not raised
    out, error = None, f"{type(e).__name__}: {str(e)[:200]}"
ms = 1000 * (time.perf_counter() - t)
peak = tack.memory_info().peak - live0
composition = tracer.stop() if tracing else None
# The output's own memory: what input and output hold together, less the input's.
out_bytes = (total(held((amr, out), root="both")) - total(held(amr))
             if out is not None and not isinstance(out, (float, int)) else 0)
del out
gc.collect()
left = tack.memory_info().live - live0
after = held(amr)
grew = {}
for key, b in after.items():
    extra = b - before.get(key, 0)
    if extra > 0:
        grew[f"{key[0]} ({key[1]})"] = extra
row = {"rank": comm.rank, "peak": peak, "left": left, "cached": total(after) - total(before),
       "top": sorted(grew.items(), key=lambda kv: -kv[1])[:6], "out": out_bytes, "ms": ms,
       "error": error, "data": total(before), "composition": composition}
rows = comm.gather(row, root=0)
if comm.rank == 0:
    print(json.dumps({"filter": name, "rows": rows}), flush=True)
