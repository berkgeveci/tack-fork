# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The dual mesh of an AMR hierarchy of image boxes, for crack-free contours across
levels (study, ``study/amr-crack-free``; not for merging). Wald's construction
("A Simple, General, and GPU Friendly Method for Computing Dual Mesh and
Iso-Surfaces of AMR Data", 2020), as Tack's octree study builds an octree's
dual grid:

- The points are every cell's centre, carrying its values exactly: point ``g``
  is the hierarchy's cell ``g`` (its boxes' cells end to end).
- Every leaf (a cell neither refined nor hidden) makes the 8 dual cells around
  its corners, each a hexahedron of the cells around that corner on the leaf's
  level, each corner snapped to the centre of the finest leaf holding it. Snapping
  is exact, in integers: a position is counted in halves of the finest level's
  cells, a cell of level ``l`` along an axis ``2 * s_l`` of them wide.
- Wald's three rules keep each shape once: none if a corner snaps to no leaf (the
  domain's outside, a hole or a hidden cell); none if one snaps to a finer level
  (that level makes it); none if one snaps to a leaf of the same level lower than
  the one making it (that leaf makes it).

The result is an ``UnstructuredTopology`` of hexahedra, collapsed where corners
repeat, which ``contour`` takes as it takes the octree's dual grid."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms import exclusive_scan
from tack.dataset.algorithms._amr_probe import _tables

__all__ = ["dual_grid"]

#: ``Ghosts.REFINEDCELL | Ghosts.HIDDENCELL``: a cell that is not a leaf.
_NOT_LEAF = tack.constant(40, tack.i32)


@tack.device_class
class _Snap:
    """Each level's boxes (by bins, as ``_HierarchySearch`` finds them), each box's
    cell-index box and its cells' start, and each level's width in halves of the
    finest level's cells, for snapping a position to the finest leaf holding it."""

    def __init__(self, amr, tables, device):
        nlevels = amr.num_levels
        scale = np.ones((nlevels, 3), np.int64)
        for level in range(nlevels - 2, -1, -1):
            scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
        starts = np.asarray(tables["lvl_start"], np.int64)
        counts = np.diff(np.concatenate([starts, [len(tables["cell_start"])]]))
        with device:
            for name in ("lvl_lo", "bin_size", "bin_dims", "bin_start", "offsets", "bin_ids",
                         "box_lo", "box_hi", "cell_start"):
                setattr(self, name, tack.array(np.ascontiguousarray(
                    tables[name], np.int64).reshape(-1), tack.i64))
            self.scale = tack.array(scale.reshape(-1), tack.i64)
            self.box_level = tack.array(np.repeat(np.arange(nlevels), counts).astype(np.int64),
                                        tack.i64)
        self.nlevels = nlevels

    @tack.func
    def box_of(self, level, q0, q1, q2):
        """The box of ``level`` holding its cell ``q``, or -1."""
        found = tack.i64(-1)
        a = 3 * level
        b0 = (q0 - self.lvl_lo[a]) // self.bin_size[a]
        b1 = (q1 - self.lvl_lo[a + 1]) // self.bin_size[a + 1]
        b2 = (q2 - self.lvl_lo[a + 2]) // self.bin_size[a + 2]
        if (b0 >= 0 and b1 >= 0 and b2 >= 0 and b0 < self.bin_dims[a]
                and b1 < self.bin_dims[a + 1] and b2 < self.bin_dims[a + 2]):
            b = self.bin_start[level] + b0 + self.bin_dims[a] * (b1 + self.bin_dims[a + 1] * b2)
            m = self.offsets[b]
            while m < self.offsets[b + 1] and found < 0:
                j = self.bin_ids[m]
                if (q0 >= self.box_lo[3 * j] and q0 < self.box_hi[3 * j]
                        and q1 >= self.box_lo[3 * j + 1] and q1 < self.box_hi[3 * j + 1]
                        and q2 >= self.box_lo[3 * j + 2] and q2 < self.box_hi[3 * j + 2]):
                    found = j
                m += 1
        return found

    @tack.func
    def local(self, b, q0, q1, q2):
        """Cell ``q`` of box ``b``'s level as an index into the box's cells."""
        nx = self.box_hi[3 * b] - self.box_lo[3 * b]
        ny = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
        return (q0 - self.box_lo[3 * b]) + nx * ((q1 - self.box_lo[3 * b + 1])
                                                 + ny * (q2 - self.box_lo[3 * b + 2]))

    @tack.func
    def snap(self, marks, x0, x1, x2):
        """``(g, level)``: the finest leaf holding the position ``x`` (in halves of
        the finest level's cells) as a cell of the hierarchy, or ``(-1, -1)``. The
        first level, from the finest, with a box holding it decides: a refined or
        hidden cell there holds no leaf."""
        g = tack.i64(-1)
        found = tack.i64(-1)
        done = 0
        for m in range(self.nlevels):
            level = self.nlevels - 1 - m
            if done == 0:
                q0 = x0 // (2 * self.scale[3 * level])
                q1 = x1 // (2 * self.scale[3 * level + 1])
                q2 = x2 // (2 * self.scale[3 * level + 2])
                b = self.box_of(level, q0, q1, q2)
                if b >= 0:
                    done = 1
                    c = self.cell_start[b] + self.local(b, q0, q1, q2)
                    if (tack.i32(marks[c]) & _NOT_LEAF) == 0:
                        g = c
                        found = level
        return g, found


@tack.func
def _entry(starts, n, g):
    """The box (an index into ``starts``, ``n`` of them) holding cell ``g``."""
    low = tack.i64(0)
    high = tack.i64(n)
    while high - low > 1:
        mid = (low + high) // 2
        if starts[mid] <= g:
            low = mid
        else:
            high = mid
    return low


@tack.kernel
def _duals(snap, marks, nboxes, write, starts, counts, connectivity):
    # A thread a cell: a leaf's 8 dual cells, each kept by Wald's rules; with
    # ``write``, each kept one's 8 corners (VTK's hexahedron order) at its start.
    for g in range(marks.shape[0]):
        kept = 0
        if (tack.i32(marks[g]) & _NOT_LEAF) == 0:
            b = _entry(snap.cell_start, nboxes, g)
            level = snap.box_level[b]
            nx = snap.box_hi[3 * b] - snap.box_lo[3 * b]
            ny = snap.box_hi[3 * b + 1] - snap.box_lo[3 * b + 1]
            local = g - snap.cell_start[b]
            i = local % nx
            j = (local // nx) % ny
            k = local // (nx * ny)
            q0 = snap.box_lo[3 * b] + i
            q1 = snap.box_lo[3 * b + 1] + j
            q2 = snap.box_lo[3 * b + 2] + k
            s0 = snap.scale[3 * level]
            s1 = snap.scale[3 * level + 1]
            s2 = snap.scale[3 * level + 2]
            corners = tack.local_array(tack.i64, 8)
            for d in range(8):
                # The dual cell around corner (q + offset) of this cell: the cells
                # q + offset - 1 + c, c in {0, 1}^3.
                p0 = q0 + (d & 1)
                p1 = q1 + ((d >> 1) & 1)
                p2 = q2 + (d >> 2)
                ok = 1
                for c in range(8):
                    if ok == 1:
                        c0 = p0 - 1 + ((c ^ (c >> 1)) & 1)
                        c1 = p1 - 1 + ((c >> 1) & 1)
                        c2 = p2 - 1 + (c >> 2)
                        v, at = snap.snap(marks, (2 * c0 + 1) * s0, (2 * c1 + 1) * s1,
                                          (2 * c2 + 1) * s2)
                        if v < 0 or at > level:
                            ok = 0                   # outside, a hole, or a finer level's
                        elif at == level and (c2 < q2 or (c2 == q2 and (
                                c1 < q1 or (c1 == q1 and c0 < q0)))):
                            ok = 0                   # a lower leaf of this level makes it
                        else:
                            corners[c] = v
                if ok == 1:
                    if write == 1:
                        for c in range(8):
                            connectivity[starts[g] + 8 * kept + c] = corners[c]
                    kept += 1
        if write == 0:
            counts[g] = 8 * kept


def dual_grid(amr, fields=None):
    """``amr``'s dual mesh (the module's docstring) as a ``DataSet``: the cells'
    centres as points, their cell fields as point fields (``fields``, all by
    default), the dual cells as hexahedra. Image boxes in 3D, one device, one
    process."""
    from tack.dataset import shapes
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1
    from tack.dataset.topology import UnstructuredTopology, uniform_cells

    boxes = [box for _, box in amr]
    if amr.dimension != 3:
        raise NotImplementedError("the study's dual mesh is 3D")
    tables = _tables(amr, boxes)
    if tables is None:
        raise NotImplementedError("the study's dual mesh takes image boxes")
    first = boxes[0]
    with first.device:
        snap = _Snap(amr, tables, first.device)
        marks = arrays._joined([box.ghosts.cells for box in boxes])
        n = marks.shape[0]
        counts = tack.empty((n,), tack.i64)
        one = tack.zeros((1,), tack.i64)
        _duals(snap, marks, len(boxes), 0, one, counts, one)
        starts = tack.empty((n,), tack.i64)
        total = exclusive_scan(counts, starts, n) if n else 0
        connectivity = tack.empty((max(total, 1),), tack.i64)
        _duals(snap, marks, len(boxes), 1, starts, counts, connectivity)
        if total == 0:
            connectivity = tack.empty((0,), tack.i64)
        # The cells' centres, box by box on the host (a study's shortcut).
        centres = []
        for box in boxes:
            coords = box.geometry.values
            lo = np.zeros(3)
            dims = np.asarray(coords.dims) - 1
            k, j, i = np.meshgrid(*(np.arange(max(m, 1)) for m in dims[::-1]), indexing="ij")
            ijk = np.stack([i, j, k], -1).reshape(-1, 3) + 0.5 + lo
            centres.append(np.asarray([coords.ox, coords.oy, coords.oz])
                           + ijk * np.asarray([coords.sx, coords.sy, coords.sz]))
        positions = np.concatenate(centres).astype(first.dtype.numpy_dtype)
        cells = total // 8
        types, offsets = uniform_cells(shapes.HEXAHEDRON, cells, tack.i64)
        topology = UnstructuredTopology(types, offsets, connectivity, num_points=n)
        data = DataSet(topology, positions, dtype=first.dtype, **first._frame())
        names = list(first.fields) if fields is None else list(fields)
        for name in names:
            values = arrays._joined([box.fields[name].values for box in boxes])
            data.fields[name] = Field(H1(data), values, first.fields[name].unit)
    return data
