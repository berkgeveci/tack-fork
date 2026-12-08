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

import os

import numpy as np

import tack
from tack import arrays
from tack.algorithms import exclusive_scan

__all__ = ["dual_grid"]

#: ``Ghosts.REFINEDCELL | Ghosts.HIDDENCELL``: a cell that is not a leaf.
_NOT_LEAF = tack.constant(40, tack.i32)


@tack.device_class
class _Snap:
    """Each level's boxes (by bins, as ``_HierarchySearch`` finds them), each box's
    cell-index box and its cells' start, and each level's width in halves of the
    finest level's cells, for snapping a position to the finest leaf holding it."""

    def __init__(self, amr, tables, slot_start, slot_lo, slot_hi, device, idt):
        """``tables``: every rank's boxes (`_hierarchy_tables`); ``slot_start``: where
        each box's cells start in this rank's arrays (its own boxes and the halo's),
        -1 for a box it does not have; ``slot_lo``, ``slot_hi``: the part of each box
        held there, in its level's cell indices (an own box whole, a halo box the
        part a seam corner can read)."""
        nlevels = amr.num_levels
        scale = np.ones((nlevels, 3), np.int64)
        for level in range(nlevels - 2, -1, -1):
            scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
        with device:
            for name in ("lvl_lo", "bin_size", "bin_dims", "bin_start", "offsets", "bin_ids",
                         "box_lo", "box_hi"):
                setattr(self, name, tack.array(np.ascontiguousarray(
                    tables[name], idt.numpy_dtype).reshape(-1), idt))
            self.slot_start = tack.array(np.asarray(slot_start).astype(idt.numpy_dtype), idt)
            self.slot_lo = tack.array(np.ascontiguousarray(slot_lo, idt.numpy_dtype)
                                      .reshape(-1), idt)
            self.slot_hi = tack.array(np.ascontiguousarray(slot_hi, idt.numpy_dtype)
                                      .reshape(-1), idt)
            self.scale = tack.array(scale.reshape(-1).astype(idt.numpy_dtype), idt)
            self.box_level = tack.array(np.asarray(tables["box_level"], np.int32), tack.i32)
        self.nlevels = nlevels

    @tack.func
    def box_of(self, level, q0, q1, q2):
        """The box of ``level`` holding its cell ``q``, or -1."""
        found = 0 * q0 - 1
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
        """Cell ``q`` of box ``b``'s level as an index into the cells held of the box
        (its slot's part)."""
        nx = self.slot_hi[3 * b] - self.slot_lo[3 * b]
        ny = self.slot_hi[3 * b + 1] - self.slot_lo[3 * b + 1]
        return (q0 - self.slot_lo[3 * b]) + nx * ((q1 - self.slot_lo[3 * b + 1])
                                                  + ny * (q2 - self.slot_lo[3 * b + 2]))

    @tack.func
    def held(self, b, q0, q1, q2):
        """Whether this rank holds box ``b``'s cell ``q``: a box it has, ``q`` in the
        part of it held."""
        return (self.slot_start[b] >= 0 and q0 >= self.slot_lo[3 * b]
                and q0 < self.slot_hi[3 * b] and q1 >= self.slot_lo[3 * b + 1]
                and q1 < self.slot_hi[3 * b + 1] and q2 >= self.slot_lo[3 * b + 2]
                and q2 < self.slot_hi[3 * b + 2])

    @tack.func
    def snap(self, marks, x0, x1, x2):
        """``(g, level)``: the finest leaf holding the position ``x`` (in halves of
        the finest level's cells) as a cell of the hierarchy, or ``(-1, -1)``. The
        first level, from the finest, with a box holding it decides: a refined or
        hidden cell there holds no leaf."""
        g = 0 * x0 - 1
        found = tack.i32(-1)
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
                    if self.held(b, q0, q1, q2):
                        c = self.slot_start[b] + self.local(b, q0, q1, q2)
                        if (tack.i32(marks[c]) & _NOT_LEAF) == 0:
                            g = c
                            found = level
        return g, found


@tack.func
def _snap_from(snap, marks, level, c0, c1, c2, hint):
    """``snap`` for a corner of a dual of ``level``, its cell ``c`` on that level: its
    own level first, then the coarser ones. A box of ``level`` holding the corner
    decides, as ``snap`` would (a leaf there is the finest, or the cell would be
    refined; a cell refined or hidden is no leaf of this dual's); none holding it,
    no finer box can (they nest in their level's boxes), so only coarser levels are
    searched. ``hint`` is a box of ``level`` to try before the bins (a level's boxes
    do not overlap, so one holding the cell is the one). Gives ``(g, at, box)``:
    ``at`` > ``level`` stands for "a finer level's"; ``box`` the box of ``level``
    found, or ``hint``."""
    g = 0 * c0 - 1
    at = tack.i32(-1)
    b = hint
    if not (b >= 0 and c0 >= snap.box_lo[3 * b] and c0 < snap.box_hi[3 * b]
            and c1 >= snap.box_lo[3 * b + 1] and c1 < snap.box_hi[3 * b + 1]
            and c2 >= snap.box_lo[3 * b + 2] and c2 < snap.box_hi[3 * b + 2]):
        b = snap.box_of(level, c0, c1, c2)
    found = hint
    if b >= 0:
        found = b
        c = snap.slot_start[b] + snap.local(b, c0, c1, c2)
        has = snap.held(b, c0, c1, c2)
        mark = tack.i32(marks[c]) if has else _NOT_LEAF
        if not has:
            g = 0 * c0 - 1                   # a box (or part) this rank has not got
        elif (mark & _NOT_LEAF) == 0:
            g = c
            at = level
        elif (mark & 8) != 0:
            g = c
            at = level + 1                   # refined: a finer level's shape
    else:
        s0 = snap.scale[3 * level]
        s1 = snap.scale[3 * level + 1]
        s2 = snap.scale[3 * level + 2]
        x0 = (2 * c0 + 1) * s0
        x1 = (2 * c1 + 1) * s1
        x2 = (2 * c2 + 1) * s2
        coarser = level - 1
        while coarser >= 0 and g < 0 and at < 0:
            q0 = x0 // (2 * snap.scale[3 * coarser])
            q1 = x1 // (2 * snap.scale[3 * coarser + 1])
            q2 = x2 // (2 * snap.scale[3 * coarser + 2])
            k = snap.box_of(coarser, q0, q1, q2)
            if k >= 0:
                if snap.held(k, q0, q1, q2):
                    c = snap.slot_start[k] + snap.local(k, q0, q1, q2)
                    if (tack.i32(marks[c]) & _NOT_LEAF) == 0:
                        g = c
                at = coarser                 # found its level: a leaf there or none
            coarser -= 1
        if g < 0:
            at = tack.i32(-1)
    return g, at, found


@tack.func
def _leaf_duals(snap, marks, g, b, level, q0, q1, q2, write, starts, connectivity,
                crossed, u, value, corners):
    """How many of leaf ``g``'s (cell ``q`` of box ``b``) 8 dual cells Wald's rules
    keep, written with ``write`` at ``starts[g]`` (8 corners each, VTK's hexahedron
    order). A corner in the leaf's own box is read there: a leaf of this level, or a
    refined cell (snapping would find a finer level: not this dual's) or a hidden
    one (no leaf); only corners outside the box are snapped. Corner 0 is a dual's
    lowest, so inside a box 7 of the 8 duals stop at it (a lower leaf makes them).
    With ``crossed``, only duals whose corners' values ``u`` hold ``value``."""
    lo0 = snap.box_lo[3 * b]
    lo1 = snap.box_lo[3 * b + 1]
    lo2 = snap.box_lo[3 * b + 2]
    nx = snap.box_hi[3 * b] - lo0
    ny = snap.box_hi[3 * b + 1] - lo1
    nz = snap.box_hi[3 * b + 2] - lo2
    kept = 0 * g
    if (q0 > lo0 and q0 < lo0 + nx - 1 and q1 > lo1 and q1 < lo1 + ny - 1
            and q2 > lo2 and q2 < lo2 + nz - 1):
        # A cell a cell or more inside its box: every corner of its 8 duals is in
        # the box. Seven have corner 0, their lowest, below this leaf: a lower leaf
        # (rule 3) or no leaf (rules 1, 2), so they are another's or none. The
        # eighth's corners are q + {0, 1}^3, read here, none lower than q.
        ok = 1
        c = 0
        while c < 8 and ok == 1:
            w = g + ((c ^ (c >> 1)) & 1) + nx * (((c >> 1) & 1) + ny * (c >> 2))
            if (tack.i32(marks[w]) & _NOT_LEAF) != 0:
                ok = 0
            else:
                corners[c] = w
            c += 1
        if ok == 1 and crossed == 1:
            low = u[corners[0]]
            high = low
            for m in range(1, 8):
                low = min(low, u[corners[m]])
                high = max(high, u[corners[m]])
            if low > value or high < value:
                ok = 0
        if ok == 1:
            if write == 1:
                for m in range(8):
                    connectivity[starts[g] + m] = corners[m]
            kept = 1 + 0 * g
        return kept
    hint = 0 * g - 1
    for d in range(8):
        # The dual cell around corner (q + offset) of this cell: the cells
        # q + offset - 1 + c, c in {0, 1}^3.
        p0 = q0 + (d & 1)
        p1 = q1 + ((d >> 1) & 1)
        p2 = q2 + (d >> 2)
        ok = 1
        c = 0
        while c < 8 and ok == 1:
            if ok == 1:
                c0 = p0 - 1 + ((c ^ (c >> 1)) & 1)
                c1 = p1 - 1 + ((c >> 1) & 1)
                c2 = p2 - 1 + (c >> 2)
                v = 0 * g - 1
                at = tack.i32(-1)
                if (c0 >= lo0 and c0 < lo0 + nx and c1 >= lo1 and c1 < lo1 + ny
                        and c2 >= lo2 and c2 < lo2 + nz):
                    w = snap.slot_start[b] + (c0 - lo0) + nx * ((c1 - lo1) + ny * (c2 - lo2))
                    if (tack.i32(marks[w]) & _NOT_LEAF) == 0:
                        v = w
                        at = level
                else:
                    v, at, hint = _snap_from(snap, marks, level, c0, c1, c2, hint)
                if v < 0 or at > level:
                    ok = 0                       # outside, a hole, or a finer level's
                elif at == level and (c2 < q2 or (c2 == q2 and (
                        c1 < q1 or (c1 == q1 and c0 < q0)))):
                    ok = 0                       # a lower leaf of this level makes it
                else:
                    corners[c] = v
            c += 1
        if ok == 1 and crossed == 1:
            low = u[corners[0]]
            high = low
            for c in range(1, 8):
                low = min(low, u[corners[c]])
                high = max(high, u[corners[c]])
            if low > value or high < value:
                ok = 0
        if ok == 1:
            if write == 1:
                for c in range(8):
                    connectivity[starts[g] + 8 * kept + c] = corners[c]
            kept += 1
    return kept


@tack.kernel
def _duals(snap, marks, row_box, row_local, nrows, write, starts, counts, connectivity,
           crossed, u, value):
    # The CPU's: a thread a row of a box (``row_box`` its box, ``row_local`` the row in
    # it), its cells along x in turn, each leaf's dual cells by _leaf_duals.
    for t in range(nrows):
        b = row_box[t]
        level = snap.box_level[b]
        nx = snap.box_hi[3 * b] - snap.box_lo[3 * b]
        ny = snap.box_hi[3 * b + 1] - snap.box_lo[3 * b + 1]
        row = row_local[t]
        q1 = snap.box_lo[3 * b + 1] + row % ny
        q2 = snap.box_lo[3 * b + 2] + row // ny
        first = snap.slot_start[b] + nx * row
        corners = tack.local_array_like(snap.slot_start, 8)
        for i in range(nx):
            g = first + i
            kept = 0 * g
            # The writing pass skips the cells the counting pass found nothing for:
            # most of them, when only crossed duals are kept.
            if (tack.i32(marks[g]) & _NOT_LEAF) == 0 and (write == 0 or counts[g] > 0):
                kept = _leaf_duals(snap, marks, g, b, level, snap.box_lo[3 * b] + i, q1, q2,
                                   write, starts, connectivity, crossed, u, value, corners)
            if write == 0:
                counts[g] = 8 * kept


@tack.kernel
def _duals_2d(snap, marks, row_box, row_local, nrows, width, write, starts, counts,
              connectivity,
              crossed, u, value):
    # A GPU's: a thread a cell, launched over (row, cell in the row), the rows as wide
    # as the widest box, so neighbouring threads take neighbouring cells; threads past
    # their row's end do nothing.
    for t, i in tack.ndindex(nrows, width):
        b = row_box[t]
        nx = snap.box_hi[3 * b] - snap.box_lo[3 * b]
        corners = tack.local_array_like(snap.slot_start, 8)
        if i < nx:
            level = snap.box_level[b]
            ny = snap.box_hi[3 * b + 1] - snap.box_lo[3 * b + 1]
            row = row_local[t]
            g = snap.slot_start[b] + nx * row + i
            kept = 0 * g
            if (tack.i32(marks[g]) & _NOT_LEAF) == 0 and (write == 0 or counts[g] > 0):
                kept = _leaf_duals(snap, marks, g, b, level, snap.box_lo[3 * b] + i,
                                   snap.box_lo[3 * b + 1] + row % ny,
                                   snap.box_lo[3 * b + 2] + row // ny, write, starts,
                                   connectivity, crossed, u, value, corners)
            if write == 0:
                counts[g] = 8 * kept


@tack.kernel
def _centres(snap, origin, spacing, row_box, row_local, nrows, out):
    # Each cell's centre, from its box's image, a thread a row of a box.
    for t in range(nrows):
        b = row_box[t]
        nx = snap.slot_hi[3 * b] - snap.slot_lo[3 * b]
        ny = snap.slot_hi[3 * b + 1] - snap.slot_lo[3 * b + 1]
        row = row_local[t]
        # The part held starts this many cells into the box (its image's origin is
        # the box's first point).
        i0 = snap.slot_lo[3 * b] - snap.box_lo[3 * b]
        j = row % ny + snap.slot_lo[3 * b + 1] - snap.box_lo[3 * b + 1]
        k = row // ny + snap.slot_lo[3 * b + 2] - snap.box_lo[3 * b + 2]
        first = snap.slot_start[b] + nx * row
        y = origin[3 * b + 1] + (j + 0.5) * spacing[3 * b + 1]
        z = origin[3 * b + 2] + (k + 0.5) * spacing[3 * b + 2]
        for i in range(nx):
            out[first + i] = [origin[3 * b] + (i0 + i + 0.5) * spacing[3 * b], y, z]


_BEGAN = [None]


def _phase(label, began=_BEGAN):
    """Study-only: with TACK_DUAL_TIMES, each phase's time after a sync."""
    import time

    if os.environ.get("TACK_DUAL_TIMES"):
        tack.sync()
        now = time.perf_counter()
        if began[0] is not None and label:
            print(f"    {label}: {(now - began[0]) * 1e3:.0f} ms", flush=True)
        began[0] = now


def _hierarchy_tables(amr, boxes):
    """Every rank's boxes, in the hierarchy's global order (each level's, rank by rank):
    each level's bins (`amr._box_bins`) and cell-index bounds, each box's cell-index
    box, level, and image origin and spacing (gathered from the ranks that hold
    them). ``boxes`` are this rank's, as ``for level, box in amr`` gives them."""
    from tack.arrays import UniformCoordinates
    from tack.dataset.amr import _box_bins

    d = amr.dimension
    mine = [[] for _ in range(amr.num_levels)]
    for level, box in boxes:
        c = box.geometry.values
        if type(c) is not UniformCoordinates or c.ORIENTED:
            raise NotImplementedError("the study's dual mesh takes image boxes")
        mine[level].append((c.ox, c.oy, c.oz, c.sx, c.sy, c.sz))
    every = amr.world._allgather(mine)
    tables = {name: [] for name in ("lvl_lo", "bin_size", "bin_dims", "bin_start", "offsets",
                                    "bin_ids", "box_lo", "box_hi", "box_level", "images")}
    start = bins = 0
    for level in range(amr.num_levels):
        level_boxes = amr._boxes[level]
        n = len(level_boxes)
        lo, hi = level_boxes[:, 0].min(axis=0), level_boxes[:, 1].max(axis=0)
        size, dims, offsets, ids = _box_bins(level_boxes, lo, hi, d)
        tables["lvl_lo"].append(lo)
        tables["bin_size"].append(size)
        tables["bin_dims"].append(dims)
        tables["bin_start"].append([bins])
        tables["offsets"].append(offsets + sum(len(x) for x in tables["bin_ids"]))
        tables["bin_ids"].append(ids + start)
        tables["box_lo"].append(level_boxes[:, 0])
        tables["box_hi"].append(level_boxes[:, 1])
        tables["box_level"].append(np.full(n, level))
        tables["images"].append(np.asarray([row for part in every for row in part[level]],
                                           np.float64).reshape(-1, 6))
        bins += len(offsets)
        start += n
    # Per box: rows of a 2D array; per level: flat.
    return {k: (np.concatenate([np.asarray(v) for v in values])
                if k in ("box_lo", "box_hi", "images")
                else np.concatenate([np.ravel(np.asarray(v)) for v in values]))
            for k, values in tables.items()}


def _owners(amr):
    """Each global box's rank, and this rank's boxes' global ids."""
    counts = amr.world._allgather([len(list(level)) for level in amr.levels])
    owner, mine, start = [], [], 0
    for level in range(amr.num_levels):
        for rank, part in enumerate(counts):
            owner.extend([rank] * part[level])
            if rank == amr.world.rank:
                mine.extend(range(start, start + part[level]))
            start += part[level]
    return np.asarray(owner, np.int64), np.asarray(mine, np.int64)


def _needs(amr, tables, owner):
    """``{rank: (global ids, lo, hi)}``: which of every rank's boxes each rank needs
    from the others, and the part of each it needs (in the box's level's cells,
    ``[lo, hi)``): a box another rank owns that overlaps one of its boxes grown by
    one cell of that box's level, compared on the finest level's lattice, and where
    they meet -- every leaf a seam corner of the rank's own leaves can snap to. The pairs that meet are found by
    bins on the current device (``_box_pairs``): testing each rank's boxes against
    every other box on the host took 2.9 s on 2 ranks over AMR-Wind's 15,598 boxes
    and 4.3 s on 4, the same on every rank."""
    from tack.dataset._box_pairs import pairs

    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    s = scale[tables["box_level"]]
    lo = tables["box_lo"] * s
    hi = tables["box_hi"] * s
    grown = np.stack([lo - s, hi + s], axis=1)
    found = pairs(grown, np.stack([lo, hi], axis=1), amr.dimension, closed=False,
                  distinct=True)
    first = found.first.numpy() if found.count else np.zeros(0, np.int64)
    second = found.second.numpy() if found.count else np.zeros(0, np.int64)
    across = owner[first] != owner[second]
    first, second = first[across], second[across]
    # The part of box ``second`` a seam corner of ``first``'s leaves can read: where it
    # meets ``first`` grown by a cell of its level, in ``second``'s level's cells (a
    # cell holding a corner overlaps that region, so the floor and ceiling keep it);
    # per rank and box, the box around every such part.
    meet_lo = np.maximum(grown[first, 0], lo[second])
    meet_hi = np.minimum(grown[first, 1], hi[second])
    part_lo = meet_lo // s[second]
    part_hi = -(-meet_hi // s[second])
    out = {}
    for rank in range(amr.world.size):
        rows = np.flatnonzero(owner[first] == rank)
        ids, at = np.unique(second[rows], return_inverse=True)
        box_lo = np.full((len(ids), 3), np.iinfo(np.int64).max, np.int64)
        box_hi = np.full((len(ids), 3), np.iinfo(np.int64).min, np.int64)
        np.minimum.at(box_lo, at, part_lo[rows])
        np.maximum.at(box_hi, at, part_hi[rows])
        out[rank] = (ids, box_lo, box_hi)
    return out


def _halo(amr, tables, owner, mine, own_marks, own_fields, slot_start, device):
    """The parts of boxes this rank needs from others (`_needs`), received: ``(ids, lo,
    hi, marks, {name: values})``, each part's cells one after another (x fastest) in
    the order of ``ids``; the parts of this rank's boxes others need, gathered from
    its joined arrays (``own_marks``, ``own_fields``, each box at ``slot_start``) and
    sent through ``tack.communication`` (one block a rank)."""
    import time

    from tack import communication as tc
    from tack.communication._kernels import gather

    world = amr.world
    t0 = time.perf_counter()
    with device:
        needs = _needs(amr, tables, owner)
    t1 = time.perf_counter()
    blocks = tc.Blocks([device], world)
    extent = tables["box_hi"] - tables["box_lo"]
    outgoing = {world.rank: {}}
    for rank in range(world.size):
        if rank == world.rank:
            continue
        ids, lo, hi = needs[rank]
        keep = owner[ids] == world.rank
        ids, lo, hi = ids[keep], lo[keep], hi[keep]
        if not len(ids):
            continue
        # Each part's cells as places in this rank's arrays, x fastest.
        places = []
        for g, a, z in zip(ids, lo, hi):
            n = z - a
            k, j, i = np.meshgrid(np.arange(n[2]), np.arange(n[1]), np.arange(n[0]),
                                  indexing="ij")
            box_lo, nx, ny = tables["box_lo"][g], extent[g, 0], extent[g, 1]
            places.append((slot_start[g] + (a[0] - box_lo[0] + i)
                           + nx * ((a[1] - box_lo[1] + j) + ny * (a[2] - box_lo[2] + k)))
                          .reshape(-1))
        with device:
            where = tack.array(np.concatenate(places).astype(np.int64), tack.i64)
            message = {"ids": tack.array(ids.astype(np.int64), tack.i64),
                       "parts": tack.array(np.concatenate([lo, hi], axis=1)
                                           .reshape(-1).astype(np.int64), tack.i64),
                       "marks": gather(own_marks, where)}
            for name, values in own_fields.items():
                message["field " + name] = gather(values, where)
        outgoing[world.rank][rank] = message
    tack.sync()
    t2 = time.perf_counter()
    received = blocks.exchange(outgoing)[world.rank]
    tack.sync()
    if os.environ.get("TACK_DUAL_TIMES"):
        print(f"    halo on rank {world.rank}: needs {(t1 - t0) * 1e3:.0f} ms, parts gathered "
              f"{(t2 - t1) * 1e3:.0f} ms, exchanged {(time.perf_counter() - t2) * 1e3:.0f} ms",
              flush=True)
    ids, parts, marks, values = [], [], [], {name: [] for name in own_fields}
    for source in sorted(received):
        message = received[source]
        ids.append(message["ids"].numpy())
        parts.append(message["parts"].numpy().reshape(-1, 6))
        marks.append(message["marks"])
        for name in own_fields:
            values[name].append(message["field " + name])
    parts = np.concatenate(parts) if parts else np.zeros((0, 6), np.int64)
    return (np.concatenate(ids) if ids else np.zeros(0, np.int64), parts[:, :3], parts[:, 3:],
            marks, values)


def dual_grid(amr, fields=None, crossing=None):
    """``amr``'s dual mesh (the module's docstring) as a ``DataSet``: the cells' centres
    as points, their cell fields as point fields (``fields``, all by default), the dual
    cells as hexahedra. With ``crossing=(name, value)``, only the dual cells whose
    values of field ``name`` hold ``value``: what a contour at that value needs.

    Over ranks (``amr.world``), each rank makes the dual cells its own leaves emit
    (rule 3: a dual cell's lowest leaf of its finest level), snapping through its
    own boxes and a halo of the others' boxes its boxes touch (`_halo`): together,
    every dual cell once. Its points are its own cells' and the halo's centres.
    Image boxes in 3D, one device a rank."""
    from tack.dataset import shapes
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1
    from tack.dataset.topology import UnstructuredTopology, uniform_cells

    if amr.dimension != 3:
        raise NotImplementedError("the study's dual mesh is 3D")
    from tack.runtime.dispatch import as_device, get_backend

    boxes = list(amr)
    first = boxes[0][1] if boxes else None
    # A rank with no boxes takes part in every exchange and makes nothing: the
    # element types and fields are a rank's that has boxes.
    known = next(k for k in amr.world._allgather(
        None if first is None else (first.dtype, list(first.fields),
                                    {n: f.values.dtype for n, f in first.fields.items()}))
        if k is not None)
    dtype, field_names, field_types = known
    names = list(field_names) if fields is None else list(fields)
    if crossing is not None and crossing[0] not in names:
        names.append(crossing[0])
    device = first.device if first is not None else as_device(get_backend())
    tables = _hierarchy_tables(amr, boxes)
    owner, mine = _owners(amr)
    _phase(None)
    # Slots: this rank's boxes whole, then the halo's parts, each one's cells one
    # after another (x fastest).
    extent = tables["box_hi"] - tables["box_lo"]
    cells_of = np.prod(np.maximum(extent, 1), axis=1)
    slot_start = np.full(len(owner), -1, np.int64)
    slot_start[mine] = np.concatenate([[0], np.cumsum(cells_of[mine])[:-1]]).astype(np.int64)
    with device:
        own_marks = (arrays._joined([b.ghosts.cells for _, b in boxes]) if boxes
                     else tack.empty((0,), tack.u8))
        own_fields = {name: (arrays._joined([arrays.materialize(b.fields[name].values)
                                             for _, b in boxes]) if boxes
                             else tack.empty((0,), field_types[name])) for name in names}
    if amr.world.size > 1:
        halo_ids, halo_lo, halo_hi, halo_marks, halo_values = _halo(
            amr, tables, owner, mine, own_marks, own_fields, slot_start, device)
    else:
        halo_ids, halo_marks, halo_values = np.zeros(0, np.int64), [], {n: [] for n in names}
        halo_lo = halo_hi = np.zeros((0, 3), np.int64)
    slot_lo = tables["box_lo"].astype(np.int64).copy()
    slot_hi = tables["box_hi"].astype(np.int64).copy()
    slot_lo[halo_ids], slot_hi[halo_ids] = halo_lo, halo_hi
    held = slot_hi - slot_lo
    held_cells = np.prod(np.maximum(held, 1), axis=1)
    slots = np.concatenate([mine, halo_ids]).astype(np.int64)
    slot_start[slots] = np.concatenate([[0], np.cumsum(held_cells[slots])[:-1]])
    total_cells = int(held_cells[slots].sum())
    if os.environ.get("TACK_DUAL_TIMES"):
        print(f"    halo: {len(halo_ids)} boxes, {int(held_cells[halo_ids].sum())} cells "
              f"(whole: {int(cells_of[halo_ids].sum())}); own {int(cells_of[mine].sum())}",
              flush=True)
    reach = int(np.abs(np.concatenate([tables["box_lo"], tables["box_hi"]])).max()) * 2 * int(
        np.prod([max(r) for r in amr.ratios]) if amr.ratios else 1) + 2
    # 32-bit indices where every index and snapped position fits: integer arithmetic
    # in 64 bits is emulated on Apple's GPUs.
    idt = tack.i32 if max(total_cells, reach) < 2**31 - 1 else tack.i64

    def rows_of(ids):
        """Each row of cells along x of the parts of boxes ``ids`` held: its box and its
        row in the part."""
        per = (held[ids, 1] * held[ids, 2]).astype(np.int64)
        box = np.repeat(ids, per)
        local = np.arange(int(per.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(per) - per, per)
        return (tack.array(box.astype(idt.numpy_dtype), idt),
                tack.array(local.astype(idt.numpy_dtype), idt), int(per.sum()))

    with device:
        snap = _Snap(amr, tables, slot_start, slot_lo, slot_hi, device, idt)
        marks = tack.concat([own_marks, *halo_marks]) if halo_marks else own_marks
        n = marks.shape[0]
        joined = {name: (tack.concat([own_fields[name], *halo_values[name]])
                         if halo_values[name] else own_fields[name]) for name in names}
        counts = tack.zeros((n,), tack.i64)        # the halo's cells emit nothing
        one = tack.zeros((1,), tack.i64)
        if crossing is None:
            test = (0, tack.zeros((1,), dtype), 0.0)
        else:
            test = (1, joined[crossing[0]], float(crossing[1]))
        row_box, row_local, nrows = rows_of(mine)
        width = int(extent[mine, 0].max()) if len(mine) else 1
        # The 2D launch on GPUs; TACK_DUAL_2D runs it on the CPU too (to test it).
        gpu = device.type != "cpu" or bool(os.environ.get("TACK_DUAL_2D"))

        def duals(*args):
            if not nrows:
                return
            if gpu:
                _duals_2d(snap, marks, row_box, row_local, nrows, width, *args)
            else:
                _duals(snap, marks, row_box, row_local, nrows, *args)

        _phase("tables, marks and fields joined, the halo exchanged")
        duals(0, one, counts, one, *test)
        _phase("counting pass")
        starts = tack.empty((n,), tack.i64)
        total = exclusive_scan(counts, starts, n) if n else 0
        _phase("scan")
        connectivity = tack.empty((max(total, 1),), tack.i64)
        duals(1, starts, counts, connectivity, *test)
        _phase("writing pass")
        if total == 0:
            connectivity = tack.empty((0,), tack.i64)
        # The cells' centres -- this rank's and the halo's -- from each box's image.
        images = tables["images"]
        origin = tack.array(np.ascontiguousarray(images[:, 0:3], dtype.numpy_dtype)
                            .reshape(-1), dtype)
        spacing = tack.array(np.ascontiguousarray(images[:, 3:6], dtype.numpy_dtype)
                             .reshape(-1), dtype)
        positions = tack.empty((n,), tack.vec(3, dtype))
        all_box, all_local, all_rows = rows_of(slots)
        if n:
            _centres(snap, origin, spacing, all_box, all_local, all_rows, positions)
        _phase("centres")
        types, offsets = uniform_cells(shapes.HEXAHEDRON, total // 8, tack.i64)
        topology = UnstructuredTopology(types, offsets, connectivity, num_points=n)
        frame = first._frame() if first is not None else {}
        data = DataSet(topology, positions, dtype=dtype, **frame)
        for name in names:
            unit = first.fields[name].unit if first is not None else None
            data.fields[name] = Field(H1(data), joined[name], unit)
    return data
