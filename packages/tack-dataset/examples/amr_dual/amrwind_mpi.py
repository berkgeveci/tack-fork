# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Crack-free AMR-Wind isosurface over MPI ranks (study/amr-crack-free): each rank reads
its share of the boxes (the reader's deal, balanced by cells), makes the dual cells its
leaves emit and contours them. `mpiexec -n N python amrwind_mpi.py`;
DEAL=space deals the boxes by slabs of space, balanced by cells."""
import os
import resource
import sys
import time

import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.expanduser("~/Work/amrex-reader"))
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset.algorithms._amr_dual import dual_grid
from tack.interop.vtk import vtk_to_dataset

F, VALUE = "mag_vorticity", 0.5
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()


def phase(label, f):
    comm.Barrier()
    t = time.perf_counter()
    out = f()
    tack.sync()
    mine = time.perf_counter() - t
    times = comm.gather(mine, root=0)
    comm.Barrier()
    if rank == 0:
        print(f"  {label}: {max(times) * 1e3:.0f} ms slowest rank "
              f"({min(times) * 1e3:.0f} fastest)", flush=True)
    return out


PLOT = os.path.expanduser("~/Data/amrwind/plt255900")
owner = None
if os.environ.get("DEAL") == "space":
    # Slabs along the longest axis, balanced by cells over every level's boxes (the
    # boxes' centres in level 0's cells), as AMReX deals boxes by space.
    from amrex_reader import read_header
    plot = read_header(PLOT)
    scale, centres, cells = 1.0, [], []
    for k, lv in enumerate(plot.levels):
        lo, hi = lv.boxes[:, 0], lv.boxes[:, 1] + 1
        centres.append((lo + hi) / 2 / scale)
        cells.append(np.prod(hi - lo, axis=1))
        if k < len(plot.ratios):
            r = plot.ratios[k]
            scale *= r if np.isscalar(r) else r[0]
    centres, cells = np.concatenate(centres), np.concatenate(cells)
    axis = int(np.argmax(centres.max(axis=0) - centres.min(axis=0)))
    order = np.argsort(centres[:, axis], kind="stable")
    share = np.cumsum(cells[order]) / cells.sum()
    owner = np.empty(len(cells), np.int64)
    owner[order] = np.minimum((share * size - 1e-12).astype(np.int64), size - 1)
vtk_amr = phase("read_plotfile", lambda: read_plotfile(PLOT, fields=[F], comm=comm,
                                                       owner=owner))
amr = phase("vtk_to_dataset", lambda: vtk_to_dataset(vtk_amr, copy=False,
                                                     world=tc.World(comm)))
cells = comm.gather(sum(b.num_cells for _, b in amr), root=0)
if rank == 0:
    print(f"{size} ranks, {os.environ.get('TACK_CPU_THREADS', 'all')} threads a rank; "
          f"{amr}; deal {os.environ.get('DEAL', 'reader')}; cells a rank {min(cells)}-{max(cells)}", flush=True)
for run in range(2):
    if rank == 0:
        print(f" run {run + 1}", flush=True)
    dual = phase("dual mesh, crossed cells", lambda: dual_grid(amr, [F], crossing=(F, VALUE)))
    surface = phase("contour of it", lambda: td.contour(dual, F, VALUE))
    duals = comm.allreduce(dual.num_cells)
    triangles = comm.allreduce(surface.num_cells)
    if rank == 0:
        print(f"  {duals} dual hexahedra, {triangles} triangles over the ranks", flush=True)
peak = comm.gather(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, root=0)
if rank == 0:
    print(f"peak RSS a rank {min(peak):.1f}-{max(peak):.1f} GiB", flush=True)
