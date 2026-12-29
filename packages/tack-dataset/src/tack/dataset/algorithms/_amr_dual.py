# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The dual mesh of an AMR hierarchy of image boxes, for contours that do not crack
between levels (``docs/design/plans/amr-crack-free-isosurfaces.md``, #557: step 1 in
one process, step 2 over MPI ranks). Wald's construction ("A Simple, General, and GPU Friendly Method for
Computing Dual Mesh and Iso-Surfaces of AMR Data", 2020, D1):

- The points are every cell's centre, carrying its values exactly: point ``g`` is
  the hierarchy's cell ``g`` (its boxes' cells end to end, in the hierarchy's
  order, as the box set numbers them).
- Every leaf (a cell neither refined nor hidden) makes the 8 dual cells around its
  corners, each a hexahedron of the cells around that corner on the leaf's level,
  each corner snapped to the centre of the finest leaf holding it. Snapping is
  exact, in integers: a position is counted in halves of the finest level's cells,
  a cell of level ``l`` along an axis ``2 * s_l`` of them wide.
- Wald's three rules keep each shape once: none if a corner snaps to no leaf (the
  domain's outside, a hole or a hidden cell); none if one snaps to a finer level
  (that level makes it); none if one snaps to a leaf of the same level lower than
  the one making it, by the cells' index on their level's lattice (that leaf makes
  it).

The result is an ``UnstructuredTopology`` of hexahedra, collapsed where corners
repeat, which ``contour`` takes as it is. Boxes are found through the hierarchy's
box table (``_box_table``, D5), copied into 32-bit indices where every index fits:
64-bit integer arithmetic is emulated on Apple's GPUs.

How the dual cells are made (D3): one kernel counts each leaf's dual cells (only
those a contour's values cross, with ``crossing``), a scan places them (by chunks of
cells with ``crossing``, below), and the same kernel writes them. A corner in the
leaf's own box is read there; only corners outside it are snapped, from the leaf's
own level, the last box found tried first, then the coarser levels (finer boxes nest
in their level's boxes, so none can hold a corner its own level does not). A cell a cell or more inside its box makes only
its eighth dual cell, from 8 loads. The CPU takes a row of a box a thread; a GPU a
cell a thread, over rows as wide as the widest box.

Over ranks (D6), each rank makes the dual cells of its own leaves, snapping through
its own boxes and a halo: the boxes other ranks own that meet one of its boxes grown
by a cell of that box's level, whole, received in one ``tack.communication``
exchange. Every rank works out from the hierarchy's box lists alone what it sends
and receives (``_needs``: the pairs by ``_box_pairs``), so there is no round of
requests. Rule 3 makes a dual cell's lowest leaf of its finest level make it, so
across the ranks each dual cell comes out once. A rank's points are its own cells'
centres, then its halo's; the halo's emit nothing. A rank with no boxes takes part
in every exchange and makes an empty mesh.

A contour's dual mesh (``crossing``) needs little more than its output
(``docs/design/plans/amr-filters-memory.md``, D4):

- **Read in place.** Cells are numbered by slot, this rank's boxes' then its
  halo's, but no array holds them so: the boxes' marks and values are read where
  they are (`_in_place`: a view of the buffer they are in, else a table of the
  boxes' arrays, else, for values a table cannot read, a copy), and the halo's
  beside them (`_Slots`), never joined.
- **The halo split.** The first exchange brings the marks and the crossed field
  alone. The fields carried to the output come once the points the dual cells use
  are known, for the halo's among them alone (`_carried_halo`: each rank asks each
  source for those cells, and the source answers from its boxes in place).
- **Counted first.** A leaf's dual cells are counted in a byte a cell, the counts
  summed by chunks of ``_CHUNK`` cells and the sums scanned (`_crossed_duals`); a
  crossed cell's corners go at its chunk's start and its chunk's earlier cells'
  counts (`_base`), so there is no start a cell. The points used are flagged in the
  same bytes, gathered by chunks (`_extract._flagged`) and the corners renumbered by a search
  within a chunk (`_rank`), so there is no new id a point.

The whole dual mesh (``dual_grid``) is its output: a count and a start a cell, and
every field's halo whole."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms import exclusive_scan
from tack.algorithms.sort import gather
from tack.arrays import _Implicit, _metadata
from tack.dataset.algorithms._extract import _flagged, _rank, _renumber_kept

__all__ = ["dual_mesh"]

#: ``Ghosts.REFINEDCELL | Ghosts.HIDDENCELL``: a cell that is not a leaf.
_NOT_LEAF = tack.constant(40, tack.i32)
#: ``Ghosts.REFINEDCELL``.
_REFINED = tack.constant(8, tack.i32)

#: How the dual cells are launched: by the device (None: a row of a box a thread on the
#: CPU, a cell a thread elsewhere), or always a cell a thread (True), for tests.
_CELL_LAUNCH = None


@tack.func
def _as_i32(x):
    return tack.i32(x)


@tack.func
def _as_i64(x):
    return tack.i64(x)


@tack.device_class
class _Snap:
    """The hierarchy's box table (``_box_table.BoxTable``) in ``idt``, each box's
    first cell in the joined arrays (``slot_start``), and each level's cell size in
    halves of the finest level's (``scale``, three a level), for snapping a position
    to the finest leaf holding it."""

    def __init__(self, table, slot_start, scale, nlevels, idt):
        def ints(array):
            return array if idt == tack.i64 else array.astype(idt)

        self.lo, self.hi = ints(table.lo), ints(table.hi)
        self.origin, self.size, self.dims = ints(table.origin), ints(table.size), \
            ints(table.dims)
        self.bin_start, self.offsets, self.ids = ints(table.bin_start), ints(table.offsets), \
            ints(table.ids)
        self.box_level = table.level.astype(tack.i32)
        self.slot_start = tack.array(np.asarray(slot_start).astype(idt.numpy_dtype), idt)
        self.scale = tack.array(np.asarray(scale).reshape(-1).astype(idt.numpy_dtype), idt)
        self.nlevels = int(nlevels)
        # A loop's index in idt: loop indices are 64-bit on GPUs, and arithmetic with
        # one is 64-bit too, which Apple's GPUs emulate (a call an add on Metal): the
        # dual cells took 2 s there with them, 0.4 s on CUDA.
        self.index = _as_i32 if idt == tack.i32 else _as_i64

    @tack.func
    def box_of(self, level, q0, q1, q2):
        """The box of ``level`` holding its cell ``q``, or -1 (``BoxTable.find``)."""
        found = 0 * q0 - 1
        a = 3 * level
        b0 = (q0 - self.origin[a]) // self.size[a]
        b1 = (q1 - self.origin[a + 1]) // self.size[a + 1]
        b2 = (q2 - self.origin[a + 2]) // self.size[a + 2]
        if (b0 >= 0 and b1 >= 0 and b2 >= 0 and b0 < self.dims[a]
                and b1 < self.dims[a + 1] and b2 < self.dims[a + 2]):
            b = self.bin_start[level] + b0 + self.dims[a] * (b1 + self.dims[a + 1] * b2)
            m = self.offsets[b]
            while m < self.offsets[b + 1] and found < 0:
                j = self.ids[m]
                if (q0 >= self.lo[3 * j] and q0 < self.hi[3 * j]
                        and q1 >= self.lo[3 * j + 1] and q1 < self.hi[3 * j + 1]
                        and q2 >= self.lo[3 * j + 2] and q2 < self.hi[3 * j + 2]):
                    found = j
                m += 1
        return found

    @tack.func
    def held(self, b):
        """Whether this rank holds box ``b``'s cells (its own, or its halo's)."""
        return self.slot_start[b] >= 0

    @tack.func
    def cell(self, b, q0, q1, q2):
        """Box ``b``'s cell ``q`` (an index of its level) as a cell of the hierarchy."""
        nx = self.hi[3 * b] - self.lo[3 * b]
        ny = self.hi[3 * b + 1] - self.lo[3 * b + 1]
        return self.slot_start[b] + (q0 - self.lo[3 * b]) + nx * (
            (q1 - self.lo[3 * b + 1]) + ny * (q2 - self.lo[3 * b + 2]))


@tack.device_class
class _Slots(_Implicit):
    """A rank's cells' values (or marks) by slot, read where they are: its own boxes'
    below ``n_own`` (``own``, `_in_place`), then its halo's (``halo``, as received),
    never joined into one array (the AMR memory plan's D4)."""

    def __init__(self, own, halo, n_own, element):
        self.own = own
        self.halo = halo
        self.n_own = n_own
        _metadata(self, n_own + arrays.size_of(halo), None, element)

    @tack.func
    def get(self, g):
        return self.own[g] if g < self.n_own else self.halo[g - self.n_own]


def _in_place(parts, starts, element):
    """``parts`` (1-D, of one element type, a box's or a message's each) end to end,
    read where they are: a view of the buffer they are in, where they are views of
    one that abut in order (an AMR hierarchy's fields and marks); else a table of
    them (`box_set._box_table`, ``starts`` each part's first value then the total);
    else, where a table cannot read them, a copy."""
    from tack.dataset.box_set import _box_table

    if not parts:
        return tack.empty((0,), element)
    if len(parts) == 1 and type(parts[0]) is tack.Array:
        return parts[0]
    view = arrays._joined_view(parts)
    if view is not None:
        return view
    table = _box_table(parts, starts)
    if table is not None:
        return table
    return tack.concat([arrays.materialize(p) for p in parts])


def _slots(own, halo, n_own, element):
    """The values by slot: ``own`` alone where there is no halo (one process: as cheap
    as a stored array), else `_Slots`."""
    return own if not arrays.size_of(halo) else _Slots(own, halo, n_own, element)


@tack.func
def _snap_from(snap, marks, level, c0, c1, c2, hint):
    """The leaf holding a corner of a dual of ``level``, its cell ``c`` on that level:
    its own level first, then the coarser ones. A box of ``level`` holding the corner
    decides (a leaf there is the finest, or the cell would be refined; a cell refined
    or hidden is no leaf of this dual's); none holding it, no finer box can (they
    nest in their level's boxes), so only coarser levels are searched. ``hint`` is a
    box of ``level`` to try before the bins (a level's boxes do not overlap, so one
    holding the cell is the one). Gives ``(g, at, box)``: the leaf's cell, or -1; its
    level, where ``at`` > ``level`` stands for "a finer level's"; the box of
    ``level`` found, or ``hint``."""
    g = 0 * c0 - 1
    at = tack.i32(-1)
    b = hint
    if not (b >= 0 and c0 >= snap.lo[3 * b] and c0 < snap.hi[3 * b]
            and c1 >= snap.lo[3 * b + 1] and c1 < snap.hi[3 * b + 1]
            and c2 >= snap.lo[3 * b + 2] and c2 < snap.hi[3 * b + 2]):
        b = snap.box_of(level, c0, c1, c2)
    found = hint
    if b >= 0:
        found = b
        c = snap.cell(b, c0, c1, c2)
        # A box this rank does not hold is no leaf of its duals: the halo holds every
        # box a corner of its own leaves' duals can snap to.
        mark = tack.i32(marks[c]) if snap.held(b) else _NOT_LEAF
        if not snap.held(b):
            g = 0 * c0 - 1
        elif (mark & _NOT_LEAF) == 0:
            g = c
            at = level
        elif (mark & _REFINED) != 0:
            g = c
            at = level + 1                   # refined: a finer level's shape
    else:
        x0 = (2 * c0 + 1) * snap.scale[3 * level]
        x1 = (2 * c1 + 1) * snap.scale[3 * level + 1]
        x2 = (2 * c2 + 1) * snap.scale[3 * level + 2]
        coarser = level - 1
        while coarser >= 0 and g < 0 and at < 0:
            q0 = x0 // (2 * snap.scale[3 * coarser])
            q1 = x1 // (2 * snap.scale[3 * coarser + 1])
            q2 = x2 // (2 * snap.scale[3 * coarser + 2])
            k = snap.box_of(coarser, q0, q1, q2)
            if k >= 0:
                c = snap.cell(k, q0, q1, q2)
                if snap.held(k) and (tack.i32(marks[c]) & _NOT_LEAF) == 0:
                    g = c
                at = coarser                 # found its level: a leaf there or none
            coarser -= 1
        if g < 0:
            at = tack.i32(-1)
    return g, at, found


@tack.func
def _crossed(u, corners, levels, nlevels):
    """Whether any of ``levels`` lies between the least and greatest of the corners'
    values (both ends included)."""
    low = u[corners[0]]
    high = low
    for m in range(1, 8):
        low = min(low, u[corners[m]])
        high = max(high, u[corners[m]])
    hit = 0
    for v in range(nlevels):
        if low <= levels[v] and levels[v] <= high:
            hit = 1
    return hit


@tack.func
def _leaf_duals(snap, marks, g, b, level, q0, q1, q2, write, base, connectivity,
                crossing, u, levels, nlevels, corners):
    """How many of leaf ``g``'s (cell ``q`` of box ``b``) 8 dual cells Wald's rules
    keep, written with ``write`` at ``base`` (8 corners each, VTK's hexahedron
    order). A corner in the leaf's own box is read there: a leaf of this level, or a
    refined cell (snapping would find a finer level: not this dual's) or a hidden one
    (no leaf); only corners outside the box are snapped. Corner 0 is a dual's lowest,
    so inside a box 7 of the 8 duals stop at it (a lower leaf makes them). With
    ``crossing``, only duals whose corners' values ``u`` hold one of ``levels``."""
    lo0 = snap.lo[3 * b]
    lo1 = snap.lo[3 * b + 1]
    lo2 = snap.lo[3 * b + 2]
    nx = snap.hi[3 * b] - lo0
    ny = snap.hi[3 * b + 1] - lo1
    nz = snap.hi[3 * b + 2] - lo2
    kept = 0 * g
    if (q0 > lo0 and q0 < lo0 + nx - 1 and q1 > lo1 and q1 < lo1 + ny - 1
            and q2 > lo2 and q2 < lo2 + nz - 1):
        # A cell a cell or more inside its box: every corner of its 8 duals is in the
        # box. Seven have corner 0, their lowest, below this leaf: a lower leaf (rule
        # 3) or no leaf (rules 1, 2), so they are another's or none. The eighth's
        # corners are q + {0, 1}^3, read here, none lower than q. Whether the values
        # cross is asked first: most cells' do not, and their marks go unread.
        for c in range(8):
            corners[c] = g + ((c ^ (c >> 1)) & 1) + nx * (((c >> 1) & 1) + ny * (c >> 2))
        ok = 1
        if crossing == 1:
            ok = _crossed(u, corners, levels, nlevels)
        c = 0
        while c < 8 and ok == 1:
            if (tack.i32(marks[corners[c]]) & _NOT_LEAF) != 0:
                ok = 0
            c += 1
        if ok == 1:
            if write == 1:
                for m in range(8):
                    connectivity[base + m] = corners[m]
            kept = 1 + 0 * g
        return kept
    hint = 0 * g - 1
    for d0 in range(8):
        # The dual cell around corner (q + offset) of this cell: the cells
        # q + offset - 1 + c, c in {0, 1}^3.
        d = snap.index(d0)
        p0 = q0 + (d & 1)
        p1 = q1 + ((d >> 1) & 1)
        p2 = q2 + (d >> 2)
        ok = 1
        c = 0
        while c < 8 and ok == 1:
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
        if ok == 1 and crossing == 1:
            ok = _crossed(u, corners, levels, nlevels)
        if ok == 1:
            if write == 1:
                for c in range(8):
                    connectivity[base + 8 * kept + c] = corners[c]
            kept += 1
    return kept


#: Cells whose dual cells are counted together, then placed by a scan of the counts
#: (with ``crossing``).
_CHUNK = tack.constant(256)


@tack.func
def _base(write, chunked, starts, counts, g):
    """Where leaf ``g``'s dual cells' corners go (``write``): ``starts[g]``, a start a
    cell; or ``chunked``, its chunk's start (``starts``, one a chunk of ``_CHUNK``)
    and 8 corners for each dual cell of the chunk's cells before it (``counts``, a
    byte a cell): at most 255 bytes read, for the few cells a surface crosses."""
    at = starts[0] - starts[0]
    if write == 1:
        if chunked == 1:
            k = g // _CHUNK
            at = starts[k]
            for h in range(k * _CHUNK, g):
                at += 8 * tack.i32(counts[h])
        else:
            at = starts[g]
    return at


@tack.func
def _counted(chunked, counts, g, kept):
    """Leaf ``g``'s count: its dual cells (``chunked``: a byte a cell) or their corners
    (an i32 a cell)."""
    if chunked == 1:
        counts[g] = kept
    else:
        counts[g] = 8 * kept


@tack.kernel
def _duals_by_row(snap, marks, row_box, row_local, nrows, write, starts, counts,
                  connectivity, crossing, u, levels, nlevels, chunked):
    # A thread a row of a box (``row_box`` its box, ``row_local`` the row in it), its
    # cells along x in turn, each leaf's dual cells by _leaf_duals.
    for t in range(nrows):
        b = row_box[t]
        level = snap.box_level[b]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
        row = row_local[t]
        q1 = snap.lo[3 * b + 1] + row % ny
        q2 = snap.lo[3 * b + 2] + row // ny
        first = snap.slot_start[b] + nx * row
        corners = tack.local_array_like(snap.slot_start, 8)
        for i0 in range(nx):
            i = snap.index(i0)
            g = first + i
            kept = 0 * g
            # The writing pass skips the cells the counting pass found nothing for:
            # most of them, when only crossed duals are kept.
            if (tack.i32(marks[g]) & _NOT_LEAF) == 0 and (write == 0 or counts[g] > 0):
                kept = _leaf_duals(snap, marks, g, b, level, snap.lo[3 * b] + i, q1, q2,
                                   write, _base(write, chunked, starts, counts, g),
                                   connectivity, crossing, u, levels, nlevels, corners)
            if write == 0:
                _counted(chunked, counts, g, kept)


@tack.kernel
def _duals_by_cell(snap, marks, row_box, row_local, nrows, width, write, starts, counts,
                   connectivity, crossing, u, levels, nlevels, chunked):
    # A thread a cell, launched over (row, cell in the row), the rows as wide as the
    # widest box, so neighbouring threads take neighbouring cells; threads past their
    # row's end do nothing.
    for t0, i0 in tack.ndindex(nrows, width):
        t = snap.index(t0)
        i = snap.index(i0)
        b = row_box[t]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        corners = tack.local_array_like(snap.slot_start, 8)
        if i < nx:
            level = snap.box_level[b]
            ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
            row = row_local[t]
            g = snap.slot_start[b] + nx * row + i
            kept = 0 * g
            if (tack.i32(marks[g]) & _NOT_LEAF) == 0 and (write == 0 or counts[g] > 0):
                kept = _leaf_duals(snap, marks, g, b, level, snap.lo[3 * b] + i,
                                   snap.lo[3 * b + 1] + row % ny,
                                   snap.lo[3 * b + 2] + row // ny, write,
                                   _base(write, chunked, starts, counts, g),
                                   connectivity, crossing, u, levels, nlevels, corners)
            if write == 0:
                _counted(chunked, counts, g, kept)


@tack.kernel
def _centres(snap, origin, spacing, row_box, row_local, nrows, out):
    # Each cell's centre, from its box's image, a thread a row of a box.
    for t in range(nrows):
        b = row_box[t]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
        row = row_local[t]
        j = row % ny
        k = row // ny
        first = snap.slot_start[b] + nx * row
        y = origin[3 * b + 1] + (j + 0.5) * spacing[3 * b + 1]
        z = origin[3 * b + 2] + (k + 0.5) * spacing[3 * b + 2]
        for i in range(nx):
            out[first + i] = [origin[3 * b] + (i + 0.5) * spacing[3 * b], y, z]


#: The most a 32-bit index, position or start may reach; past it they are 64-bit
#: (tests lower it to run those paths on small hierarchies).
_I32_MOST = 2**31 - 1

#: Rows a thread sums in ``_row_totals``.
_TOTAL_ROWS = 256


@tack.kernel
def _row_totals(snap, counts, row_box, row_local, nrows, block, partial):
    # The counts of each block of ``block`` rows, summed in 64 bits: the total is
    # known before the scan, on the device, from a few thousand partial sums.
    for t in range(partial.shape[0]):
        s = tack.i64(0)
        stop = min((t + 1) * block, nrows)
        for r in range(t * block, stop):
            b = row_box[r]
            nx = snap.hi[3 * b] - snap.lo[3 * b]
            first = snap.slot_start[b] + nx * row_local[r]
            for i in range(nx):
                s += tack.i64(counts[first + i])
        partial[t] = s


@tack.kernel
def _chunk_totals(counts, n, nchunks, totals):
    # Each chunk of ``_CHUNK`` cells' corners: 8 for each of its cells' dual cells.
    for k in range(nchunks):
        s = 0
        for g in range(k * _CHUNK, min(k * _CHUNK + _CHUNK, n)):
            s += 8 * tack.i32(counts[g])
        totals[k] = s


@tack.kernel
def _mark_used(connectivity, used):
    # 1 for every point a dual cell uses: the same byte from every cell using it.
    for k in range(connectivity.shape[0]):
        used[connectivity[k]] = 1


@tack.kernel
def _places(kept, at, xs, n, m, out):
    # How many of the ``m`` kept points lie below each of ``xs`` (at most ``n``, the
    # flags' length).
    for i in range(xs.shape[0]):
        x = xs[i]
        if x >= n:
            out[i] = m
        else:
            out[i] = _rank(kept, at, x)


@tack.kernel
def _owner_slots(kept, first, count, firsts, boxes, nslots, owner_start, out):
    # Kept points ``first`` to ``first + count`` (halo cells of one rank's boxes) as
    # that rank's own cells: their box found by bisecting the boxes' first cells, as
    # ``_centres_at`` does, then its place in the box from the box's first cell there.
    for p in range(count):
        g = kept[first + p]
        lo = 0 * g
        hi = 0 * g + nslots - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if firsts[mid] <= g:
                lo = mid
            else:
                hi = mid - 1
        out[p] = owner_start[boxes[lo]] + (g - firsts[lo])


@tack.kernel
def _centres_at(snap, origin, spacing, firsts, boxes, nslots, kept, out):
    # The centre of each kept cell g: its box found by bisecting the boxes' first
    # cells (``firsts``, increasing, of boxes ``boxes`` in slot order), then its
    # place in the box.
    for p in range(kept.shape[0]):
        g = kept[p]
        lo = 0 * g
        hi = 0 * g + nslots - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if firsts[mid] <= g:
                lo = mid
            else:
                hi = mid - 1
        b = boxes[lo]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
        local = g - firsts[lo]
        i = local % nx
        j = (local // nx) % ny
        k = local // (nx * ny)
        out[p] = [origin[3 * b] + (i + 0.5) * spacing[3 * b],
                  origin[3 * b + 1] + (j + 0.5) * spacing[3 * b + 1],
                  origin[3 * b + 2] + (k + 0.5) * spacing[3 * b + 2]]


def _agreed(amr, compute):
    """``compute(boxes)`` (this rank's ``(level, box)`` pairs) on each rank that has
    boxes, as every rank gets it (collective): the first such rank's answer. Any
    exception on any rank is raised on every rank (``partitioned.agree``: the rank
    that raised its own, the others one of its kind and message), so no rank leaves
    the others waiting in an exchange; in situ, a hang is worse than an error.
    ``ValueError`` where no rank has boxes."""
    from tack.dataset._box_store import store_of
    from tack.dataset.partitioned import agree

    # PROTOTYPE: a table's boxes are alike, so its first answers for all.
    boxes = [(0, amr.levels[0][0])] if store_of(amr) is not None else list(amr)
    answers = agree(amr.world, lambda: ("ok", compute(boxes)) if boxes else None)
    answer = next((a for a in answers if a is not None), None)
    if answer is None:
        raise ValueError("the hierarchy has no boxes")
    return answer[1]


def _described(names, rows):
    """What every rank needs of the boxes (``_agreed``'s ``compute``): their element
    type, frame (origin, unit, time) and device type, and each field ``(name, key)``'s
    element type and unit; refusing boxes other than images along the axes of one
    element type, origin and unit (``rows``, this rank's ``_image_rows``), or on more
    than one device (``_box_device``: a box's marks', 1 us; ``DataSet.device``
    searches every part, 27 us a box, 0.4 s on AMR-Wind)."""
    def compute(boxes):
        from tack.dataset.amr import _box_device

        first = boxes[0][1]
        if len({_box_device(box) for _, box in boxes}) > 1:
            raise NotImplementedError("the dual mesh of a hierarchy takes its boxes on one "
                                      "device")
        if rows is None:
            raise NotImplementedError("the dual mesh of a hierarchy takes image boxes "
                                      "along the axes, of one element type, origin and "
                                      "unit")
        return {"dtype": first.dtype, "frame": first._frame(),
                "fields": {name: (arrays.dtype_of(first.fields[key].values),
                                  first.fields[key].unit) for name, key in names}}

    return compute


def _rows(ids, extent, idt):
    """Each row of cells along x of boxes ``ids`` (global): its box and its row in
    the box, as ``idt`` arrays, and their number."""
    ids = np.asarray(ids, np.int64)
    per = (extent[ids, 1] * extent[ids, 2]).astype(np.int64)
    box = np.repeat(ids, per)
    local = np.arange(int(per.sum()), dtype=np.int64) - np.repeat(np.cumsum(per) - per, per)
    return (tack.array(box.astype(idt.numpy_dtype), idt),
            tack.array(local.astype(idt.numpy_dtype), idt), int(per.sum()))


def _needs(amr, owner, scale, device):
    """``{rank: global ids}``: the boxes each rank needs from the others, those another
    rank owns that meet one of its boxes grown by one cell of that box's level (on the
    finest level's lattice): every leaf a corner of the rank's own leaves' duals can
    snap to. Found by bins on ``device`` (``_box_pairs``); testing box against box on
    the host took 2.9 to 5.5 s on AMR-Wind's 15,598 boxes, this 30 ms."""
    from tack.dataset._box_pairs import pairs

    level_of = np.concatenate([np.full(len(amr._boxes[level]), level, np.int64)
                               for level in range(amr.num_levels)])
    every = np.concatenate([np.asarray(amr._boxes[level], np.int64).reshape(-1, 2, 3)
                            for level in range(amr.num_levels)])
    s = scale[level_of]
    lo, hi = every[:, 0] * s, every[:, 1] * s
    with device:
        found = pairs(np.stack([lo - s, hi + s], axis=1), np.stack([lo, hi], axis=1),
                      amr.dimension, closed=False, distinct=True)
        first = found.first.numpy() if found.count else np.zeros(0, np.int64)
        second = found.second.numpy() if found.count else np.zeros(0, np.int64)
    across = owner[first] != owner[second]
    first, second = first[across], second[across]
    return {rank: np.unique(second[owner[first] == rank]) for rank in range(amr.world.size)}


def _halo(amr, owner, scale, boxes, names, device):
    """The halo this rank needs (``_needs``), received whole through
    ``tack.communication`` (one block a rank, one exchange): ``(ids, marks,
    {name: values})``, a list each, one entry a source rank in order: its boxes'
    global ids, and their cells' marks and values of the fields ``names``, one box
    after another in that order. This rank's boxes go to the ranks that need them.
    A contour asks for the field it crosses alone; the fields it carries come for the
    halo cells its dual cells use (`_carried_halo`)."""
    from tack import communication as tc

    world = amr.world
    needs = _needs(amr, owner, scale, device)
    mine = {int(g): box for g, (_, box) in zip(np.flatnonzero(owner == world.rank), boxes)}
    outgoing = {}
    for rank in range(world.size):
        send = [int(g) for g in needs[rank] if owner[g] == world.rank]
        if rank == world.rank or not send:
            continue
        with device:
            message = {"ids": tack.array(np.asarray(send, np.int64), tack.i64),
                       "marks": tack.concat([mine[g].ghosts.cells for g in send])}
            for name, key in names:
                message["field " + name] = tack.concat(
                    [arrays.materialize(mine[g].fields[key].values) for g in send])
        outgoing[rank] = message
    received = tc.Blocks([device], world).exchange({world.rank: outgoing})[world.rank]
    del outgoing
    ids, marks, values = [], [], {name: [] for name, _ in names}
    for source in sorted(received):
        message = received[source]
        ids.append(message["ids"].numpy())
        marks.append(message["marks"])
        for name, _ in names:
            values[name].append(message["field " + name])
    return ids, marks, values


def _carried_halo(world, device, carried, own_of, kept, places, sources, slot_firsts,
                  slot_boxes, owner_start):
    """The carried fields' values at the halo points a contour's dual cells use,
    ``{name: [values from each source rank, in order]}``: a second, small exchange
    once those points are known, rather than every field's halo whole (D4). Each rank
    asks each source for its points as the source's own cells (``owner_start``, each
    box's first cell among its rank's), ``places[s]`` to ``places[s + 1]`` of
    ``kept`` being source ``sources[s]``'s; each answers from its boxes' values read
    where they are (``own_of(name, key)``, one field's at a time). Collective."""
    from tack import communication as tc

    blocks = tc.Blocks([device], world)
    asks = {}
    with device:
        for s, source in enumerate(sources):
            first, count = int(places[s]), int(places[s + 1] - places[s])
            if not count:
                continue
            out = tack.empty((count,), tack.i64)
            _owner_slots(kept, first, count, slot_firsts, slot_boxes, len(slot_boxes),
                         owner_start, out)
            asks[int(source)] = {"cells": out}
    asked = blocks.exchange({world.rank: asks})[world.rank]
    del asks
    answers = {rank: {} for rank in asked}
    with device:
        for name, key in carried:
            values = own_of(name, key)
            for rank, message in asked.items():
                cells = message["cells"]
                answers[rank]["field " + name] = gather(values, cells, cells.shape[0])
            del values
    del asked
    received = blocks.exchange({world.rank: answers})[world.rank]
    return {name: [received[source]["field " + name] for source in sorted(received)]
            for name, _ in carried}


def dual_mesh(amr, names, crossing=None):
    """``amr``'s dual mesh (the module's docstring) as a ``DataSet``: the cells' centres
    as points, the cell fields ``names`` (``(name, key)`` pairs, each box's
    ``fields[key]`` the point field ``name``) as point fields, the dual cells as
    hexahedra. With ``crossing=(name, levels)``, only the dual cells whose values of
    field ``name`` hold one of ``levels``: what a contour at those values needs.
    Image boxes along the axes in 3D, on one device a rank. Over ranks (collective),
    this rank's own leaves' dual cells, its points its own cells' centres and then
    its halo's."""
    from tack.dataset import shapes
    from tack.dataset._box_table import box_table
    from tack.dataset.algorithms._amr_advection import _owners
    from tack.dataset.algorithms._amr_probe import _image_rows
    from tack.dataset.amr import _box_device
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1
    from tack.dataset.topology import UnstructuredTopology, uniform_cells
    from tack.runtime.dispatch import as_device, get_backend

    if amr.dimension != 3:
        raise NotImplementedError("the dual mesh of a hierarchy is 3D")
    from tack.dataset._box_store import store_of

    world = amr.world
    store = store_of(amr)
    if store is not None:               # PROTOTYPE: read off the table, one box made
        boxes = [(0, amr.levels[0][0])]
        rows = store.rows()
        known = _described(names, rows)(boxes)
        wholes = {name: whole for name, _, whole, _ in store.fields}
    else:
        boxes = list(amr)
        rows = _image_rows([box for _, box in boxes]) if boxes else np.zeros((0, 9))
        known = _agreed(amr, _described(names, rows))
    dtype = known["dtype"]
    if world.size > 1:
        frames = [f for f in world._allgather(
            (str(dtype), boxes[0][1].origin, boxes[0][1].unit) if boxes else None) if f]
        if any(f != frames[0] for f in frames):
            raise NotImplementedError("the dual mesh of a hierarchy takes boxes of one "
                                      "element type, origin and unit on every rank")
    device = _box_device(boxes[0][1]) if boxes else as_device(get_backend())
    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    # Every rank's boxes in the hierarchy's order (each level's, rank by rank): their
    # images, gathered, and ranks.
    level_of = (store.level_of if store is not None else
                np.asarray([level for level, _ in boxes], np.int64))
    parts = [[rows[level_of == level] for level in range(nlevels)]]
    if world.size > 1:
        parts = world._allgather(parts[0])
    images = np.concatenate([part[level] for level in range(nlevels) for part in parts]) \
        .reshape(-1, 9)
    owner, mine = _owners(amr)
    extent = np.concatenate([amr._boxes[level][:, 1] - amr._boxes[level][:, 0]
                             for level in range(nlevels)])
    cells_of = np.prod(np.maximum(extent, 1), axis=1).astype(np.int64)
    # A contour fetches the halo of the field it crosses alone (D4); the whole dual
    # mesh, of every field, since all its points are its output.
    fetched = names if crossing is None else [(n, k) for n, k in names if n == crossing[0]]
    if world.size > 1:
        halo_ids, halo_marks, halo_values = _halo(amr, owner, scale, boxes, fetched, device)
    else:
        halo_ids, halo_marks, halo_values = [], [], {}
    # Slots: this rank's boxes, then its halo's, each box's cells one after another.
    sources = np.cumsum([0] + [int(cells_of[ids].sum()) for ids in halo_ids])
    slots = np.concatenate([mine, *halo_ids]).astype(np.int64)
    slot_start = np.full(len(owner), -1, np.int64)
    slot_start[slots] = np.concatenate([[0], np.cumsum(cells_of[slots])[:-1]])
    n = int(cells_of[slots].sum())
    n_own = int(cells_of[mine].sum())
    reach = 2 * int(np.abs(np.concatenate([amr._boxes[level].reshape(-1, 3)
                                           for level in range(nlevels)])).max() + 1) \
        * int(scale[0].max()) + 2
    # 32-bit indices where every index and snapped position fits.
    idt = tack.i32 if max(n, reach) < _I32_MOST else tack.i64
    own_starts = np.concatenate([[0], np.cumsum(cells_of[mine])]).astype(np.int64)
    halo_starts = np.concatenate([[0], np.cumsum([arrays.size_of(m) for m in halo_marks])]) \
        .astype(np.int64)

    def own_of(name, key):
        # This rank's boxes' values of field ``name`` (``key`` in each box), read
        # where they are.
        if store is not None:
            return wholes[name]
        return _in_place([box.fields[key].values for _, box in boxes], own_starts,
                         known["fields"][name][0])

    with device:
        table = box_table(amr, device)
        snap = _Snap(table, slot_start, scale, nlevels, idt)
        marks = _slots(store.marks["cells"] if store is not None else
                       _in_place([box.ghosts.cells for _, box in boxes], own_starts, tack.u8),
                       _in_place(halo_marks, halo_starts, tack.u8), n_own, tack.u8)
        row_box, row_local, nrows = _rows(mine, extent, idt)
        width = int(extent[mine, 0].max()) if len(mine) else 1
        if crossing is None:
            test = (0, tack.zeros((1,), dtype), tack.zeros((1,), dtype), 0)
        else:
            name, levels = crossing
            element = known["fields"][name][0]
            u = _slots(own_of(name, dict(names)[name]),
                       _in_place(halo_values.get(name, []), halo_starts, element), n_own,
                       element)
            contoured = u
            if element.numpy_dtype.kind in "iu":
                # An integer field (a mask, labels) crosses as values of the geometry's
                # type, as contour cuts it: read through a cast, not copied.
                element = dtype
                u = arrays.Cast(u, dtype)
            levels = tack.array(np.asarray(levels, element.numpy_dtype).reshape(-1), element)
            test = (1, u, levels, int(levels.shape[0]))
        by_cell = device.type != "cpu" if _CELL_LAUNCH is None else bool(_CELL_LAUNCH)

        def duals(*args):
            if not nrows:
                return
            if by_cell:
                _duals_by_cell(snap, marks, row_box, row_local, nrows, width, *args)
            else:
                _duals_by_row(snap, marks, row_box, row_local, nrows, *args)

        origin = tack.array(np.ascontiguousarray(images[:, 0:3], dtype.numpy_dtype)
                            .reshape(-1), dtype)
        spacing = tack.array(np.ascontiguousarray(images[:, 3:6], dtype.numpy_dtype)
                             .reshape(-1), dtype)
        if crossing is None:
            connectivity, total = _every_dual(duals, snap, row_box, row_local, nrows, n, idt,
                                              test)
            # Every cell's centre, this rank's and its halo's: point g is cell g; and
            # every field's values, its output.
            positions = tack.empty((n,), tack.vec(3, dtype))
            all_box, all_local, all_rows = _rows(slots, extent, idt)
            if all_rows:
                _centres(snap, origin, spacing, all_box, all_local, all_rows, positions)
            m = n
            fields = {}
            for name, key in names:
                own = ([wholes[name]] if store is not None else
                       [arrays.materialize(box.fields[key].values) for _, box in boxes])
                own = [arrays._joined(own)] if own else []
                halo = halo_values.get(name, [])
                fields[name] = (tack.empty((0,), known["fields"][name][0])
                                if not own and not halo
                                else own[0] if not halo else tack.concat([*own, *halo]))
        else:
            connectivity, total, kept, at, m = _crossed_duals(duals, n, n_own, idt, test)
            del marks, u, test
            positions = tack.empty((m,), tack.vec(3, dtype))
            firsts = tack.array(slot_start[slots].astype(idt.numpy_dtype), idt)
            boxes_of = tack.array(slots.astype(idt.numpy_dtype), idt)
            if m:
                _centres_at(snap, origin, spacing, firsts, boxes_of, len(slots), kept,
                            positions)
            fields = {crossing[0]: gather(contoured, kept, m)}
            del contoured
            carried = [(nm, key) for nm, key in names if nm != crossing[0]]
            # The kept points below the halo, then below each source's halo.
            places = np.zeros(len(sources), np.int64)
            if m:
                xs = tack.array(np.asarray([n_own + int(x) for x in sources], np.int64))
                out = tack.empty((len(sources),), tack.i64)
                _places(kept, at, xs, n, m, out)
                places = out.numpy()
            del at
            m_own = int(places[0])
            halo = {}
            if world.size > 1 and carried:
                owner_start = np.zeros(len(owner), np.int64)
                order = np.argsort(owner, kind="stable")
                before = np.cumsum(cells_of[order]) - cells_of[order]
                first = np.searchsorted(owner[order], owner[order])
                owner_start[order] = before - before[first]
                senders = [int(owner[ids[0]]) for ids in halo_ids]
                halo = _carried_halo(world, device, carried, own_of, kept, places, senders,
                                     firsts, boxes_of,
                                     tack.array(owner_start, tack.i64))
            for name, key in carried:
                values = own_of(name, key)
                own = gather(values, kept, m_own)
                del values
                parts = [p for p in halo.get(name, []) if p.shape[0]]
                fields[name] = tack.concat([own, *parts]) if parts else own
            del kept
        types, offsets = uniform_cells(shapes.HEXAHEDRON, total // 8, tack.i64)
        topology = UnstructuredTopology(types, offsets, connectivity, num_points=m)
        data = DataSet(topology, positions, dtype=dtype, **known["frame"])
        for name, _ in names:
            data.fields[name] = Field(H1(data), fields[name], known["fields"][name][1])
    return data


def _every_dual(duals, snap, row_box, row_local, nrows, n, idt, test):
    """The whole dual mesh's corners (``dual_grid``), counted a cell at a time (an
    i32 a cell: its output is sized by the cells anyway), placed by a scan of a start
    a cell, and written: ``(connectivity, total)``."""
    one = tack.zeros((1,), tack.i64)
    # At most 64 corners a cell: counts in 32 bits, their sums in 64.
    counts = tack.zeros((n,), tack.i32)        # the halo's cells make nothing
    duals(0, one, counts, one, *test, 0)
    # The starts and corners in 32 bits where they fit (the corners are cell
    # ids, as idt holds them): on AMR-Wind 1.1 GB less, with 105M corners.
    total = 0
    if nrows:
        partial = tack.empty(((nrows + _TOTAL_ROWS - 1) // _TOTAL_ROWS,), tack.i64)
        _row_totals(snap, counts, row_box, row_local, nrows, _TOTAL_ROWS, partial)
        total = int(partial.numpy().sum())
    wide = idt if total < _I32_MOST else tack.i64
    starts = tack.empty((n,), wide)
    if n:
        exclusive_scan(counts, starts, n)
    connectivity = tack.empty((max(total, 1),), idt)
    if total:
        duals(1, starts, counts, connectivity, *test, 0)
    else:
        connectivity = tack.empty((0,), idt)
    return connectivity, total


def _crossed_duals(duals, n, n_own, idt, test):
    """The dual cells a contour's values cross, sized by their count (D4): each own
    cell's count of them in a byte, the counts summed by chunks of ``_CHUNK`` cells
    and the sums scanned (no start a cell), each crossed cell's corners written at
    its chunk's start and its chunk's earlier cells' counts; then the points they use
    flagged in the same bytes, gathered in order (`_flagged`) and the corners
    renumbered by their place among them (`_rank`; no new id a point). Gives
    ``(connectivity, total, kept, at, m)``: the corners, renumbered, their number,
    the ``m`` kept points' slots (increasing) and `_rank`'s table of them."""
    one = tack.zeros((1,), tack.i64)
    flags = tack.zeros((max(n, 1),), tack.u8)        # the halo's cells make nothing
    duals(0, one, flags, one, *test, 1)
    nchunks = -(-n_own // int(_CHUNK))
    totals = tack.empty((max(nchunks, 1),), tack.i32)
    total = 0
    if nchunks:
        _chunk_totals(flags, n_own, nchunks, totals)
        total = int(totals.numpy().astype(np.int64).sum())
    # The chunks' starts and the corners in 32 bits where they fit.
    wide = idt if total < _I32_MOST else tack.i64
    at = tack.empty((nchunks + 1,), wide)
    if nchunks:
        exclusive_scan(totals, at, nchunks, close=True)
    del totals
    connectivity = tack.empty((total,), idt)
    if total:
        duals(1, at, flags, connectivity, *test, 1)
    del at
    flags.fill(0)
    if total:
        _mark_used(connectivity, flags)
    kept, at, m = _flagged(flags, n, idt)
    del flags
    if total:
        _renumber_kept(connectivity, kept, at)
    return connectivity, total, kept, at, m
