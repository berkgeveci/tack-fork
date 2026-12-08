# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Projection to points across box faces against a ghost layer (study, #549 D7).

Box by box, a point on a box face is the mean of the box's own cells, so siblings
disagree on the points they share. A ghost layer (``ghost_cells(amr, 1)``) fixes that by
copying the siblings' cells around each box first. This reads them in place instead:
each point's cells in its level's index space, a cell outside its own box found by the
level's bins (the box holding it), with nothing copied.

Checked against the ghost layer's projection, gathered back to each box's own points:
equal bit for bit wherever every cell around a point inside the level's domain is in
one of the level's boxes (the cells are summed in the same order). At a coarse-fine
face the ghost layer holds coarse values and this reads none, so they differ there by
design. `python faces_vs_ghosts.py [amrwind]`."""
import os
import sys
import time

import numpy as np

import tack
import tack.dataset as td
from tack.dataset.algorithms.project import _GridPoints, _onto_points
from tack.dataset.amr import _box_bins
from tack.dataset.box_set import box_set


@tack.device_class
class _LevelBins:
    """Every level's boxes (global ids, the hierarchy's order) with each level's bins:
    ``find(level, q)`` the box of that level holding cell index ``q``, or -1."""

    def __init__(self, amr):
        lo_all, hi_all, level_of, first = [], [], [], [0]
        origin, size, dims, start, dom_lo, dom_hi = [], [], [], [], [], []
        offsets, ids = [], []
        for level in range(amr.num_levels):
            boxes = amr.boxes(level)
            lo, hi = amr.level_domain(level)
            s, d, off, idx = _box_bins(boxes, lo, hi, amr.dimension)
            lo_all.append(boxes[:, 0]); hi_all.append(boxes[:, 1])
            level_of.append(np.full(len(boxes), level))
            origin.append(lo); size.append(s); dims.append(d)
            dom_lo.append(lo); dom_hi.append(hi)
            start.append(sum(len(o) for o in offsets))
            offsets.append(np.asarray(off) + sum(len(i) for i in ids))
            ids.append(np.asarray(idx) + first[-1])
            first.append(first[-1] + len(boxes))

        def i64(parts):
            return tack.array(np.ascontiguousarray(np.concatenate(
                [np.ravel(np.asarray(p, np.int64)) for p in parts])), tack.i64)

        self.box_lo, self.box_hi, self.box_level = i64(lo_all), i64(hi_all), i64(level_of)
        self.origin, self.size, self.dims = i64(origin), i64(size), i64(dims)
        self.dom_lo, self.dom_hi = i64(dom_lo), i64(dom_hi)
        self.start, self.offsets, self.ids = i64([start]), i64(offsets), i64(ids)

    @tack.func
    def holds(self, j, q0, q1, q2):
        return (q0 >= self.box_lo[3 * j] and q0 < self.box_hi[3 * j]
                and q1 >= self.box_lo[3 * j + 1] and q1 < self.box_hi[3 * j + 1]
                and q2 >= self.box_lo[3 * j + 2] and q2 < self.box_hi[3 * j + 2])

    @tack.func
    def find(self, level, q0, q1, q2):
        found = -1
        r = 3 * level
        b0 = (q0 - self.origin[r]) // self.size[r]
        b1 = (q1 - self.origin[r + 1]) // self.size[r + 1]
        b2 = (q2 - self.origin[r + 2]) // self.size[r + 2]
        if (b0 >= 0 and b1 >= 0 and b2 >= 0 and b0 < self.dims[r] and b1 < self.dims[r + 1]
                and b2 < self.dims[r + 2]):
            b = self.start[level] + b0 + self.dims[r] * (b1 + self.dims[r + 1] * b2)
            m = self.offsets[b]
            while m < self.offsets[b + 1] and found < 0:
                if self.holds(self.ids[m], q0, q1, q2):
                    found = self.ids[m]
                m += 1
        return found

    @tack.func
    def in_domain(self, level, q0, q1, q2):
        r = 3 * level
        return (q0 >= self.dom_lo[r] and q0 < self.dom_hi[r] and q1 >= self.dom_lo[r + 1]
                and q1 < self.dom_hi[r + 1] and q2 >= self.dom_lo[r + 2]
                and q2 < self.dom_hi[r + 2])


@tack.kernel
def _means_across_faces(grid, bins, values, out, complete):
    # As _cell_means_at_points, the cells in the same order, a cell outside the box
    # read from the sibling holding it.
    for p in grid:
        box = grid.boxes[p[2] // grid.nz]
        k = p[2] % grid.nz
        level = bins.box_level[box]
        total = values[grid.cell_start[box]] * 0
        n = 0
        whole = 1
        for dk in range(2):
            for dj in range(2):
                for di in range(2):
                    ci = p[0] - 1 + di
                    cj = p[1] - 1 + dj
                    ck = k - 1 + dk
                    at = -1
                    if ci >= 0 and ci < grid.cx and cj >= 0 and cj < grid.cy and ck >= 0 \
                            and ck < grid.cz:
                        at = grid.cell_start[box] + ci + grid.cx * (cj + grid.cy * ck)
                    else:
                        q0 = bins.box_lo[3 * box] + ci
                        q1 = bins.box_lo[3 * box + 1] + cj
                        q2 = bins.box_lo[3 * box + 2] + ck
                        j = bins.find(level, q0, q1, q2)
                        if j >= 0:
                            nx = bins.box_hi[3 * j] - bins.box_lo[3 * j]
                            ny = bins.box_hi[3 * j + 1] - bins.box_lo[3 * j + 1]
                            at = grid.cell_start[j] + (q0 - bins.box_lo[3 * j]) + nx * (
                                (q1 - bins.box_lo[3 * j + 1])
                                + ny * (q2 - bins.box_lo[3 * j + 2]))
                        elif bins.in_domain(level, q0, q1, q2):
                            whole = 0
                    if at >= 0:
                        if n == 0:
                            total = values[at]
                        else:
                            total += values[at]
                        n += 1
        place = grid.point_start[box] + p[0] + grid.nx * (p[1] + grid.ny * k)
        out[place] = total / n
        complete[place] = whole


@tack.kernel
def _own_points(grid, shift, gdims, gstart, grown, out):
    # Each box's own points' values from its grown box's (shifted by its ghost layer).
    for p in grid:
        box = grid.boxes[p[2] // grid.nz]
        k = p[2] % grid.nz
        gx = gdims[3 * box] + 1
        gy = gdims[3 * box + 1] + 1
        out[grid.point_start[box] + p[0] + grid.nx * (p[1] + grid.ny * k)] = grown[
            gstart[box] + (p[0] + shift[3 * box]) + gx * ((p[1] + shift[3 * box + 1])
                                                          + gy * (k + shift[3 * box + 2]))]


def compare(amr, name, runs=2):
    bs = box_set(amr, [name])
    cells = bs.fields[name].values
    n = bs.num_points
    out = tack.empty((n,), cells.dtype)
    complete = tack.empty((n,), tack.i32)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        bins = _LevelBins(amr)
        for grid in bs.topology.point_grids():
            _means_across_faces(_GridPoints(*grid), bins, cells, out, complete)
        tack.sync()
        times.append(time.perf_counter() - t)
    ghost_times = []
    for _ in range(runs):
        t = time.perf_counter()
        grown = td.ghost_cells(amr, 1)
        tack.sync()
        t_fill = time.perf_counter() - t
        gbs = box_set(grown, [name])
        gvals = _onto_points(gbs, gbs.fields[name], gbs.fields[name].values)
        tack.sync()
        ghost_times.append((t_fill, time.perf_counter() - t))
    # The grown boxes' extents, in the box set's order: each box's ghost shift.
    lo = np.concatenate([amr.boxes(level)[:, 0] for level in range(amr.num_levels)])
    elo = np.concatenate([grown._extents[level][:, 0] for level in range(amr.num_levels)])
    ehi = np.concatenate([grown._extents[level][:, 1] for level in range(amr.num_levels)])
    shift = tack.array((lo - elo).reshape(-1).astype(np.int64), tack.i64)
    gdims = tack.array((ehi - elo).reshape(-1).astype(np.int64), tack.i64)
    ref = tack.empty((n,), cells.dtype)
    for grid in bs.topology.point_grids():
        _own_points(_GridPoints(*grid), shift, gdims, gbs.topology.point_start, gvals, ref)
    a, b, whole = out.numpy(), ref.numpy(), complete.numpy() == 1
    same = a[whole] == b[whole]
    print(f"  across faces: {', '.join(f'{x * 1e3:.0f}' for x in times)} ms; ghost layer: fill "
          f"{', '.join(f'{f * 1e3:.0f}' for f, _ in ghost_times)} ms, fill and projection "
          f"{', '.join(f'{g * 1e3:.0f}' for _, g in ghost_times)} ms", flush=True)
    print(f"  {n} points; {whole.sum()} with every cell around them in the level: "
          f"{same.sum()} equal bit for bit ({(~same).sum()} not)", flush=True)
    if (~whole).any():
        print(f"  {(~whole).sum()} at coarse-fine faces: largest difference "
              f"{float(np.abs(a[~whole] - b[~whole]).max()):.3g} (ghost layer coarse values)",
              flush=True)
    # The seams: box by box (own cells only) against across faces, at box-face points.
    own = _onto_points(bs, bs.fields[name], cells).numpy()
    print(f"  box by box differs from across faces at {(own != a).sum()} points "
          f"(the seams it leaves)", flush=True)


tack.set_default_device("cpu")
if len(sys.argv) > 1 and sys.argv[1] == "amrwind":
    sys.path.insert(0, os.path.expanduser("~/Work/amrex-reader"))
    import vtkmodules.vtkCommonDataModel  # noqa: F401
    from amrex_reader import read_plotfile

    from tack.interop.vtk import vtk_to_dataset

    F = "mag_vorticity"
    amr = vtk_to_dataset(read_plotfile(os.path.expanduser("~/Data/amrwind/plt255900"),
                                       fields=[F]), copy=True)
    print(f"AMR-Wind: {amr}", flush=True)
    compare(amr, F)
else:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
    from test_amr import amr_of, image

    spec = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4)), ((0, 4, 0), (8, 4, 4))],
            [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2)), ((2, 2, 4), (8, 4, 2))],
            [((6, 6, 6), (4, 2, 2))]]
    levels = [[image(lo, cells, h) for lo, cells in level]
              for level, h in zip(spec, [1.0, 0.5, 0.25])]
    amr = amr_of(levels, [2, 2])
    print(f"Tack's test hierarchy, siblings meeting: {amr}", flush=True)
    compare(amr, "c")
