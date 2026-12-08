# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""AMR-Wind's crack-free isosurface (mag_vorticity 0.5) checked as Jeff asks on #558: open
and non-manifold edges, duplicate and zero-area triangles, edges walked the same way twice."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Work/amrex-reader"))
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile

import tack.dataset as td
from tack.dataset.algorithms._amr_dual import dual_grid
from tack.interop.vtk import vtk_to_dataset

F, VALUE = "mag_vorticity", 0.5
amr = vtk_to_dataset(read_plotfile(os.path.expanduser("~/Data/amrwind/plt255900"), fields=[F]), copy=False)
t = time.perf_counter()
surface = td.contour(dual_grid(amr, [F], crossing=(F, VALUE)), F, VALUE)
print(f"surface in {time.perf_counter() - t:.1f} s", flush=True)
tri = np.asarray(surface.topology.connectivity.numpy(), np.int64).reshape(-1, 3)
pos = surface.positions().astype(np.float64)
n = np.int64(len(pos))
degenerate = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])
good = tri[~degenerate]
a, b, c = good[:, 0], good[:, 1], good[:, 2]
lo = np.concatenate([np.minimum(a, b), np.minimum(b, c), np.minimum(c, a)])
hi = np.concatenate([np.maximum(a, b), np.maximum(b, c), np.maximum(c, a)])
_, counts = np.unique(lo * n + hi, return_counts=True)
directed = np.concatenate([a * n + b, b * n + c, c * n + a])
_, once = np.unique(directed, return_counts=True)
s = np.sort(good, axis=1)
duplicates = len(s) - len(np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2])) if n < 2**21 else \
    len(s) - len(np.unique(s, axis=0))
areas = 0.5 * np.linalg.norm(np.cross(pos[b] - pos[a], pos[c] - pos[a]), axis=1)
longest = np.maximum.reduce([np.linalg.norm(pos[b] - pos[a], axis=1),
                             np.linalg.norm(pos[c] - pos[b], axis=1),
                             np.linalg.norm(pos[a] - pos[c], axis=1)])
flat = int((areas <= 1e-9 * longest * longest).sum())
# Open edges on the domain's boundary are the dual mesh's half cell (D4), not cracks.
from tack.dataset.amr import _lattice

spacing0, origin0 = _lattice(next(iter(amr.levels[0])), 3)
world = pos + np.asarray(surface.origin, np.float64)
lo_b, hi_b = (origin0 + np.asarray(v, np.float64) * spacing0 for v in amr.domain)
keys = np.unique(lo * n + hi, return_counts=True)
edge_keys = keys[0][keys[1] == 1]
p, q = edge_keys // n, edge_keys % n
near = lambda d: d <= 0.5 * spacing0 * (1 + 1e-6)
boundary = ((near(world - lo_b)[p] & near(world - lo_b)[q])
            | (near(hi_b - world)[p] & near(hi_b - world)[q])).any(axis=1)
print(f"open edges on the domain's boundary {int(boundary.sum())}, inside {int((~boundary).sum())}",
      flush=True)
print(f"{len(good)} triangles ({int(degenerate.sum())} with a repeated point dropped), "
      f"{len(pos)} points: open edges {int((counts == 1).sum())}, non-manifold "
      f"{int((counts > 2).sum())}, duplicates {duplicates}, zero-area {flat}, edges walked the "
      f"same way twice {int((once > 1).sum())}", flush=True)
