# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Advection through an AMR hierarchy of image boxes in one process: ``streamlines``
and ``advect`` of an ``AMRDataSet`` run the advection kernel (``_advect``) on a mesh of
every level's cells at once, so a particle crosses from box to box and level to level
inside one launch, with no handoff between boxes. (Box by box, as pieces, a particle
stops at every box face and goes on in the next round: AMR-Wind's 1000 streamlines of
200 steps over its 15,598 boxes took 63.6 s that way and 0.36 s this way, on 8 CPU
threads.)

The mesh (``_HierarchyMesh``) answers what ``_advect`` and the fields read by cell id
ask of a mesh (``by_id._MeshSearch``'s): ``find_from(p, hint)``, the cell holding
``p`` -- the finest leaf, by the levels' lattices, as ``probe`` finds it
(``_amr_probe._HierarchySearch.locate``), its id the hierarchy's (its boxes' cells end
to end, as the fields are read) -- trying the particle's last cell first,
where it holds ``p`` well inside (``shapes.WELL_INSIDE``): a leaf no finer box covers,
so no other leaf can hold ``p`` then; ``ncells``; and ``cells.point_id`` for point
data. The velocity is the boxes' values end to end, read where they are (a view of
their buffer, ``tack.arrays.Concatenate`` of its runs, or a table of the boxes' own
arrays: ``_end_to_end``) as for one dataset (``_CellValues``, ``_PointValues``): at
each point the finest leaf's, as VTK's ``vtkAMRInterpolatedVelocityField`` takes the
finest box's.

Over MPI ranks (``across_ranks``) each rank advects through its own boxes and a halo
of the others' parts within a step's reach, received whole where it fits the room
there is, else in rounds (``_rounds``), and kept while the values are unchanged;
what only the boxes decide (their search and the halo's layout, a part each) is
kept on the hierarchy too, until ``AMRDataSet.release_search``."""

import numpy as np

import tack
from tack import arrays
from tack.dataset import _batches, shapes, units
from tack.dataset.algorithms._amr_probe import _HierarchySearch, _search
from tack.dataset.by_id import _as_vectors, _CellValues, _NoPolyhedra, _PointValues

__all__ = ["across_ranks", "hierarchy_mesh"]

#: log2 of the cells in a bucket of the cell-to-box table: 512, fewer than a box of
#: 8^3 cells has, so a bucket of such boxes spans at most two.
_BUCKET = tack.constant(9)


@tack.func
def _slot_of_cell(cell_slot, slot_start, e):
    """The slot (a box whose values are here, in the order they are joined) holding
    cell ``e`` of the joined values: its bucket's first slot, then as many steps as
    slots start in the bucket after it."""
    q = cell_slot[e >> _BUCKET]
    while slot_start[q + 1] <= e:
        q += 1
    return q


@tack.device_class
class _HierarchyCells(_NoPolyhedra):
    """The hierarchy's cells by id, for point data (``by_id._PointValues``): each cell's
    corners as the points of the part of its box here (its window: ``box_lo`` and
    ``box_hi`` are the windows' corners), in VTK's order."""

    def __init__(self, box_lo, box_hi, slot_start, slot_box, point_start, cell_slot,
                 dimension):
        self.box_lo = box_lo
        self.box_hi = box_hi
        self.slot_start = slot_start
        self.slot_box = slot_box
        self.point_start = point_start
        self.cell_slot = cell_slot
        self.dimension = dimension

    @tack.func
    def num_points(self, e):
        return 8 if self.dimension == 3 else 4

    @tack.func
    def point_id(self, e, j):
        q = _slot_of_cell(self.cell_slot, self.slot_start, e)
        b = self.slot_box[q]
        nx = self.box_hi[3 * b] - self.box_lo[3 * b]
        ny = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
        local = e - self.slot_start[q]
        i = local % nx
        rest = local // nx
        k = rest // ny
        return self.point_start[b] + (i + ((j ^ (j >> 1)) & 1)) + (
            (rest - k * ny + ((j >> 1) & 1)) + (k + (j >> 2)) * (ny + 1)) * (nx + 1)


@tack.device_class
class _HierarchyMesh(_HierarchySearch):
    """The hierarchy as one mesh for advection (the module's docstring)."""

    def __init__(self, tables, dimension, dtype, device, ncells):
        super().__init__(tables, dimension, dtype, device)
        self._slots(tables["cell_start"], ncells, device)

    @classmethod
    def _over(cls, search, cell_start, point_start, win_lo, win_hi, ncells, device):
        """A mesh over ``search``'s tables (a ``_HierarchySearch`` of every box), which it
        shares, with the values here laid out as ``cell_start``, ``point_start`` and the
        windows ``[win_lo, win_hi)`` give (host arrays, a box each): across ranks a
        layout's, whose kept tables are then these four and the slots alone."""
        mesh = cls.__new__(cls)
        mesh.__dict__.update(search.__dict__)
        with device:
            for name, table in (("cell_start", cell_start), ("point_start", point_start),
                                ("win_lo", win_lo), ("win_hi", win_hi)):
                setattr(mesh, name, tack.array(np.ascontiguousarray(
                    table, np.int64).reshape(-1), tack.i64))
        mesh._slots(cell_start, ncells, device)
        return mesh

    def _slots(self, cell_start, ncells, device):
        # The boxes whose values are here (every box in one process; across ranks a
        # rank's own and its halo's), in the order their values are joined: slots.
        starts = np.asarray(cell_start, np.int64)
        slot_box = np.flatnonzero(starts >= 0)
        slot_box = slot_box[np.argsort(starts[slot_box], kind="stable")]
        total = np.concatenate([starts[slot_box], [ncells]])
        buckets = (ncells >> int(_BUCKET)) + 1
        first = np.searchsorted(total, np.arange(buckets, dtype=np.int64) << int(_BUCKET),
                                side="right") - 1
        with device:
            # Each slot's first cell and, past the last, the total: where a cell's slot
            # ends; and each slot's box.
            self.slot_start = tack.array(total, tack.i64)
            self.slot_box = tack.array(slot_box.astype(np.int64), tack.i64)
            self.cell_slot = tack.array(first.astype(np.int64), tack.i64)
        self.ncells = int(ncells)
        self.cells = _HierarchyCells(self.win_lo, self.win_hi, self.slot_start,
                                     self.slot_box, self.point_start, self.cell_slot,
                                     int(self.DIMENSION))

    def for_advection(self, marks):
        mesh = self.with_marks(marks)
        mesh.LATTICE_TIES = 1
        return mesh

    @tack.func
    def find(self, p):
        """``(e, kind, pc, tet)``: the finest leaf holding ``p`` (``ncells`` for none)."""
        b, local, pc, held = self.locate(p)
        e = self.ncells + 0 * b
        kind = 0
        if b >= 0:
            ci, cj, ck = self._corner(b, local, 0)
            at = self.held_at(b, ci + self.box_lo[3 * b], cj + self.box_lo[3 * b + 1],
                              ck + self.box_lo[3 * b + 2])
            if at >= 0:                         # a cell whose values are here
                e = at
                kind = self.kind
        return e, kind, pc, -1

    @tack.func
    def find_from(self, p, hint):
        """``find``, trying cell ``hint`` first: taken where it holds ``p`` well inside
        (``shapes.WELL_INSIDE``), as ``_MeshSearch.find_from`` takes it -- a leaf, which
        no finer box covers, so no other leaf holds ``p`` -- its coordinates computed as
        ``locate`` computes them."""
        e = self.ncells + 0 * hint
        kind = 0
        pc = p - p
        if hint >= 0 and hint < self.ncells:
            pts = tack.local_array_like(self.lo, 24)
            q = _slot_of_cell(self.cell_slot, self.slot_start, hint)
            b = self.slot_box[q]
            # The cell's place in its box's window, then in the box.
            w = hint - self.slot_start[q]
            wx = self.win_hi[3 * b] - self.win_lo[3 * b]
            wy = self.win_hi[3 * b + 1] - self.win_lo[3 * b + 1]
            wr = w // wx
            wk = wr // wy
            cx = self.box_hi[3 * b] - self.box_lo[3 * b]
            cy = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
            local = (w - wr * wx + self.win_lo[3 * b] - self.box_lo[3 * b]) + cx * (
                (wr - wk * wy + self.win_lo[3 * b + 1] - self.box_lo[3 * b + 1])
                + cy * (wk + self.win_lo[3 * b + 2] - self.box_lo[3 * b + 2]))
            ox = self.box_origin[3 * b]
            oy = self.box_origin[3 * b + 1]
            oz = self.box_origin[3 * b + 2]
            sx = self.box_spacing[3 * b]
            sy = self.box_spacing[3 * b + 1]
            sz = self.box_spacing[3 * b + 2]
            for n in range(8 if self.DIMENSION == 3 else 4):
                ci, cj, ck = self._corner(b, local, n)
                pts[3 * n] = ox + ci * sx
                pts[3 * n + 1] = oy + cj * sy
                pts[3 * n + 2] = oz + ck * sz
            converged = 0
            inside = 0
            if self.DIMENSION == 3:
                pc, converged = self.hexa.world_to_parametric(pts, p)
                inside = self.hexa.is_inside(pc, -shapes.WELL_INSIDE)
            else:
                pc, converged = self.quad.world_to_parametric(pts, p)
                inside = self.quad.is_inside(pc, -shapes.WELL_INSIDE)
            if converged == 1 and inside == 1:
                e = hint
                kind = self.kind
        if e == self.ncells:
            e, kind, pc, tet = self.find(p)
        return e, kind, pc, -1


def _velocity_kind(box, name):
    from tack.dataset.spaces import H1, Constant, Values

    field = box.fields[name]
    units.uniform(f"advection of {name!r}", field.unit)
    if arrays.width_of(field.values) != 3:
        raise TypeError("advection needs a field of 3-vectors")
    space = field.space
    if isinstance(space, Values) and space.on in ("points", "cells"):
        return space.on
    if isinstance(space, H1) and space.order == 1:
        return "points"
    if isinstance(space, Constant):
        return "cells"
    raise NotImplementedError(f"AMR advection needs a velocity on points (linear) or cells; "
                              f"{name!r} is in {type(space).__name__}")


def _velocities(boxes, field, dtype):
    return [_as_vectors(arrays.materialize(box.fields[field].values), dtype) for box in boxes]


def hierarchy_mesh(amr, field, locator=None):
    """``(box, mesh, velocity)`` for advecting through ``amr`` by ``field`` (a name):
    one of its boxes, for the frame, element type and units; the hierarchy's mesh
    (``_HierarchyMesh``); the velocity by the hierarchy's cell ids, 3-vectors on
    points or cells. Image boxes, one device, one process. ``locator`` must be None:
    the hierarchy's search is its levels' lattices."""
    if locator is not None:
        raise ValueError("an AMR hierarchy is searched by its levels' lattices: give it "
                         "no locator")
    if not isinstance(field, str):
        raise TypeError(f"advection through an AMR hierarchy takes the velocity by name, "
                        f"not a {type(field).__name__}")

    if amr.world.size > 1 or amr.layers:
        raise NotImplementedError(
            "advection through an AMR hierarchy is for one process and boxes without "
            "ghost layers: across ranks, or after ghost_cells, advect its boxes as pieces "
            "(amr._as_pieces())")
    boxes = [box for _, box in amr]
    first = boxes[0]
    # The mesh depends on the boxes alone, which a hierarchy never changes: made once
    # and kept on it, the search probe uses (57 ms a call on AMR-Wind's 15,598
    # boxes, of a call of about 100).
    search = _search(amr, boxes)
    if search is None:
        raise NotImplementedError(
            "advection through an AMR hierarchy takes image boxes on one device: advect "
            "other boxes as pieces (amr._as_pieces())")
    kinds = {_velocity_kind(box, field) for box in boxes}
    if len(kinds) != 1:
        raise ValueError("AMR advection needs one velocity association across its boxes")
    with first.device:
        # Read where they are: a view of the boxes' buffer, else through a table of
        # their arrays (_end_to_end), not joined into a copy.
        mesh = search.for_advection(_end_to_end([b.ghosts.cells for b in boxes]))
        values = _end_to_end(_velocities(boxes, field, first.dtype))
        velocity = _PointValues(values) if kinds == {"points"} else _CellValues(values)
    return first, mesh, velocity


# -- across ranks ---------------------------------------------------------------------

#: The least a rank's halo reaches beyond its leaves, in cells of each leaf's level.
_HALO = 1

#: The least a rank stages to send in a round of the halo's exchange, when its sends
#: and the halo do not fit the room there is (``_rounds``) and go in rounds, each a
#: slice of what each rank sends each other (``_AcrossRanks._values``).
_SEND_BYTES = 64 << 20


def _rounds(sending, halo, device):
    """This rank's rounds for the halo's exchange: one where its sends and the halo
    (``sending`` and ``halo`` bytes) fit the room (``_batches.room``) or it is unknown
    (the companion plan's D1, rule 6: whole when it fits); else as many as keep a
    round's sends, and the slice it receives beside the halo, within what the halo
    leaves, each sending at least ``_SEND_BYTES``."""
    room = _batches.room(device)
    if room is None or sending + halo <= room or not sending:
        return 1
    per = max((room - halo) // 2, _SEND_BYTES)
    return -(-sending // per)


def _widths(spacings, reach, dimension, limits):
    """The halo in each level's cells, including the cell on an exact end face.
    Once it spans the hierarchy, a longer step needs no more cells."""
    finest = np.asarray(spacings)[:, :dimension].min(axis=1)
    with np.errstate(over="ignore", divide="ignore"):
        cells = np.floor(abs(reach) / finest) + 1
    return np.clip(np.nan_to_num(cells, nan=_HALO), _HALO, limits).astype(np.int64)


@tack.kernel
def _chunk_speeds(values, n, chunk, out):
    # The halo is an axis-aligned box: bound displacements on each axis directly.
    for c in range(out.shape[0]):
        top = abs(values[c * chunk][0])
        stop = min(c * chunk + chunk, n)
        for i in range(c * chunk, stop):
            v = values[i]
            top = max(top, max(abs(v[0]), max(abs(v[1]), abs(v[2]))))
        out[c] = top


def _fastest(values):
    """Largest absolute velocity component; squaring would overflow for finite fields."""
    n = arrays.size_of(values)
    if not n:
        return 0.0
    chunk = 4096
    out = tack.empty((-(-n // chunk),), arrays.dtype_of(values))
    _chunk_speeds(values, n, chunk, out)
    return float(np.max(out.numpy()))


@tack.kernel
def _owners_of(mesh, points, owner, ranks, held):
    # Each point's finest leaf by the search over every rank's boxes, and its rank.
    for i in range(points.shape[0]):
        b, e, pc, h = mesh.locate(points[i])
        r = tack.i32(-1)
        if b >= 0:
            r = owner[b]
        ranks[i] = r
        held[i] = h


@tack.kernel
def _gather_window_rows(src, at, rows_at, nparts, lo, hi, box_lo, box_hi, start, plus, row0, nrows,
                 first, count, out):
    # Of the windows [lo, hi) of boxes [box_lo, box_hi) end to end -- part p's rows (x
    # runs, then y, then z) from ``rows_at[p]``, its elements from ``at[p]`` -- rows
    # ``row0`` on, each row's elements among ``[first, first + count)`` copied from
    # ``src`` (part p's box's values from ``start[p]``) into ``out`` from ``first``;
    # ``plus`` 1 for points (the windows' corners), 0 for cells. A thread a row, its
    # part by a binary search of ``rows_at``.
    for r in range(nrows):
        row = row0 + r
        a = tack.i64(0)
        b = tack.i64(nparts)
        while b - a > 1:
            m = (a + b) // 2
            if rows_at[m] <= row:
                a = m
            else:
                b = m
        p = a
        local = row - rows_at[p]
        wx = hi[3 * p] - lo[3 * p] + plus
        wy = hi[3 * p + 1] - lo[3 * p + 1] + plus
        j = local % wy
        k = local // wy
        nx = box_hi[3 * p] - box_lo[3 * p] + plus
        ny = box_hi[3 * p + 1] - box_lo[3 * p + 1] + plus
        g0 = at[p] + local * wx
        s = start[p] + (lo[3 * p] - box_lo[3 * p]) + nx * (
            (lo[3 * p + 1] - box_lo[3 * p + 1] + j) + ny * (lo[3 * p + 2] - box_lo[3 * p + 2] + k))
        for g in range(max(g0, first), min(g0 + wx, first + count)):
            out[g - first] = src[s + g - g0]


@tack.kernel
def _put(part, out, at):
    # ``part`` into ``out`` from ``at``.
    for i in range(part.shape[0]):
        out[at + i] = part[i]


@tack.kernel
def _as_halo(marks):
    # A halo cell is another rank's: a whole step ending there hands the particle off.
    for i in range(marks.shape[0]):
        marks[i] = tack.u8(tack.i32(marks[i]) | 1)


def _owners(amr):
    """Each box's rank, in the hierarchy's global order (each level's, rank by rank),
    and this rank's boxes' global ids."""
    counts = amr.world._allgather([len(level) for level in amr.levels])
    owner, mine, start = [], [], 0
    for level in range(amr.num_levels):
        for rank, part in enumerate(counts):
            owner.extend([rank] * part[level])
            if rank == amr.world.rank:
                mine.extend(range(start, start + part[level]))
            start += part[level]
    return np.asarray(owner, np.int64), np.asarray(mine, np.int64)


def _sizes(amr):
    """Each box's cells and points (global order), as ``_amr_probe._tables`` counts
    them."""
    d = amr.dimension
    lo = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])[:, 0]
    hi = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])[:, 1]
    live = np.arange(3) < d
    return (np.prod(np.maximum(hi - lo, 1), axis=1),
            np.prod(np.where(live, hi - lo + 1, 1), axis=1))


@tack.kernel
def _near_leaves(search, first, second, level_of, scale, widths, nlevels, dimension, needed):
    # Pair p is needed where a leaf of box ``first[p]`` (a cell of it no box of the next
    # level covers, by the levels' bins) lies within ``widths[level]`` cells of its
    # level of box ``second[p]``: the cells of ``first``'s level that ``second``
    # covers, grown by that and clipped to ``first``, searched until one is a leaf.
    for p in range(first.shape[0]):
        a = first[p]
        b = second[p]
        la = level_of[a]
        lb = level_of[b]
        width = widths[la]
        lo0 = tack.i64(0)
        hi0 = tack.i64(0)
        lo1 = tack.i64(0)
        hi1 = tack.i64(0)
        lo2 = tack.i64(0)
        hi2 = tack.i64(0)
        for d in range(3):
            sa = scale[3 * la + d]
            sb = scale[3 * lb + d]
            alo = search.box_lo[3 * a + d]
            ahi = search.box_hi[3 * a + d]
            flo = alo
            fhi = max(ahi, alo + 1)
            if d < dimension:
                flo = max((search.box_lo[3 * b + d] * sb) // sa - width, alo)
                fhi = min(-((-(search.box_hi[3 * b + d] * sb)) // sa) + width, ahi)
            if d == 0:
                lo0 = flo
                hi0 = fhi
            elif d == 1:
                lo1 = flo
                hi1 = fhi
            else:
                lo2 = flo
                hi2 = fhi
        found = 0
        finer = la + 1 < nlevels
        r0 = tack.i64(1)
        r1 = tack.i64(1)
        r2 = tack.i64(1)
        if finer:
            r0 = scale[3 * la] // scale[3 * la + 3]
            r1 = scale[3 * la + 1] // scale[3 * la + 4]
            r2 = scale[3 * la + 2] // scale[3 * la + 5]
        if dimension == 2:
            r2 = tack.i64(1)
        # The footprint holds a leaf where the next level's boxes, coarsened, cover less
        # than all of it: their covered volume summed over the boxes the level's bins
        # give, each counted in the bin of its meeting's low corner. Exact where those
        # boxes lie on whole cells of this level (as AMReX's do); else walk the cells.
        scan = 1
        if hi0 <= lo0 or hi1 <= lo1 or hi2 <= lo2:
            scan = 0
        elif not finer:
            found = 1                       # the finest level's cells are all leaves
            scan = 0
        else:
            lf = la + 1
            a3 = 3 * lf
            f0 = lo0 * r0
            g0 = hi0 * r0
            f1 = lo1 * r1
            g1 = hi1 * r1
            f2 = lo2 * r2
            g2 = hi2 * r2
            s0 = search.bin_size[a3]
            s1 = search.bin_size[a3 + 1]
            s2 = search.bin_size[a3 + 2]
            o0 = search.lvl_lo[a3]
            o1 = search.lvl_lo[a3 + 1]
            o2 = search.lvl_lo[a3 + 2]
            bx0 = max((f0 - o0) // s0, 0)
            bx1 = min((g0 - 1 - o0) // s0, search.bin_dims[a3] - 1)
            by0 = max((f1 - o1) // s1, 0)
            by1 = min((g1 - 1 - o1) // s1, search.bin_dims[a3 + 1] - 1)
            bz0 = max((f2 - o2) // s2, 0)
            bz1 = min((g2 - 1 - o2) // s2, search.bin_dims[a3 + 2] - 1)
            covered = tack.i64(0)
            misaligned = 0
            for bz in range(bz0, bz1 + 1):
                for by in range(by0, by1 + 1):
                    for bx in range(bx0, bx1 + 1):
                        b = search.bin_start[lf] + bx + search.bin_dims[a3] * (
                            by + search.bin_dims[a3 + 1] * bz)
                        for m in range(search.offsets[b], search.offsets[b + 1]):
                            j = search.bin_ids[m]
                            m0 = max(search.box_lo[3 * j], f0)
                            n0 = min(search.box_hi[3 * j], g0)
                            m1 = max(search.box_lo[3 * j + 1], f1)
                            n1 = min(search.box_hi[3 * j + 1], g1)
                            m2 = max(search.box_lo[3 * j + 2], f2)
                            n2 = min(search.box_hi[3 * j + 2], g2)
                            if (m0 < n0 and m1 < n1 and m2 < n2 and (m0 - o0) // s0 == bx
                                    and (m1 - o1) // s1 == by and (m2 - o2) // s2 == bz):
                                if (search.box_lo[3 * j] % r0 != 0
                                        or search.box_hi[3 * j] % r0 != 0
                                        or search.box_lo[3 * j + 1] % r1 != 0
                                        or search.box_hi[3 * j + 1] % r1 != 0
                                        or search.box_lo[3 * j + 2] % r2 != 0
                                        or search.box_hi[3 * j + 2] % r2 != 0):
                                    misaligned = 1
                                else:
                                    covered += ((n0 - m0) // r0) * ((n1 - m1) // r1) * (
                                        (n2 - m2) // r2)
            if misaligned == 0:
                scan = 0
                if covered < (hi0 - lo0) * (hi1 - lo1) * (hi2 - lo2):
                    found = 1
        k = lo2
        while k < hi2 and found == 0 and scan == 1:
            j = lo1
            while j < hi1 and found == 0:
                i = lo0
                while i < hi0 and found == 0:
                    leaf = 1
                    if finer:
                        # Covered where a box of the next level holds its first or
                        # its last child.
                        if search._box_of(la + 1, i * r0, j * r1, k * r2) >= 0:
                            leaf = 0
                        elif search._box_of(la + 1, i * r0 + r0 - 1, j * r1 + r1 - 1,
                                            k * r2 + r2 - 1) >= 0:
                            leaf = 0
                    if leaf == 1:
                        found = 1
                    i += 1
                j += 1
            k += 1
        needed[p] = found


def _halo_pairs(amr, owner, widths, search=None):
    """``(first, second)``: box ``first`` grown by ``widths[level]`` cells of its level
    meets box ``second`` of another rank, compared on the finest level's lattice; found
    by bins on the current device (``_box_pairs``). With ``search`` (the levels' bins
    over every box), only where ``second`` comes within that of a leaf of ``first``
    (``_near_leaves``): a finer box deep inside a coarse box's refined cells is no
    neighbour of its leaves."""
    from tack.dataset._box_pairs import pairs

    scale, level_of, lo, hi = _finest(amr)
    s = scale[level_of]
    widths = np.asarray(widths, np.int64)
    grow = widths[level_of][:, None] * s
    found = pairs(np.stack([lo - grow, hi + grow], axis=1),
                  np.stack([lo, hi], axis=1), amr.dimension, closed=False, distinct=True)
    first = found.first.numpy().astype(np.int64) if found.count else np.zeros(0, np.int64)
    second = found.second.numpy().astype(np.int64) if found.count else np.zeros(0, np.int64)
    across = owner[first] != owner[second]
    first, second = first[across], second[across]
    if search is None or not len(first):
        return first, second
    needed = tack.empty((len(first),), tack.i32)
    _near_leaves(search, tack.array(first, tack.i64), tack.array(second, tack.i64),
                 tack.array(level_of.astype(np.int64), tack.i64),
                 tack.array(scale.reshape(-1), tack.i64), tack.array(widths, tack.i64), len(scale),
                 amr.dimension, needed)
    keep = needed.numpy() == 1
    return first[keep], second[keep]


def _finest(amr):
    """Per level its cells' size in the finest level's (``(levels, 3)``), each box's level,
    and each box's corners on the finest level's lattice (global order)."""
    nlevels = sum(len(boxes) > 0 for boxes in amr._boxes)
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    level_of = np.concatenate([np.full(len(amr._boxes[level]), level)
                               for level in range(nlevels)]).astype(np.int64)
    s = scale[level_of]
    every = np.concatenate([amr._boxes[level] for level in range(nlevels)])
    return scale, level_of, every[:, 0] * s, every[:, 1] * s


def _windows(amr, owner, first, second, widths):
    """The parts of boxes each rank holds of other ranks' (``(rank, box, lo, hi)`` rows,
    by rank, then box): for each pair, where ``second`` meets ``first`` grown by
    ``widths[level]`` cells of ``first``'s level, in ``second``'s level's cells (a cell
    overlapping it counts), and of the pairs of one rank and box the box around their
    parts. Along an axis past the hierarchy's dimension, the box's extent."""
    scale, level_of, lo, hi = _finest(amr)
    every = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])
    if not len(first):
        return (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3), np.int64),
                np.zeros((0, 3), np.int64))
    s1 = scale[level_of[first]]
    s2 = scale[level_of[second]]
    grow = np.asarray(widths, np.int64)[level_of[first]][:, None] * s1
    meet_lo = np.maximum(lo[first] - grow, lo[second])
    meet_hi = np.minimum(hi[first] + grow, hi[second])
    part_lo = meet_lo // s2
    part_hi = -(-meet_hi // s2)
    live = np.arange(3) < amr.dimension
    part_lo = np.where(live, part_lo, every[second, 0])
    part_hi = np.where(live, part_hi, every[second, 1])
    rank = owner[first]
    keys, at = np.unique(rank * len(owner) + second, return_inverse=True)
    out_lo = np.full((len(keys), 3), np.iinfo(np.int64).max, np.int64)
    out_hi = np.full((len(keys), 3), np.iinfo(np.int64).min, np.int64)
    np.minimum.at(out_lo, at, part_lo)
    np.maximum.at(out_hi, at, part_hi)
    return keys // len(owner), keys % len(owner), out_lo, out_hi


#: The most runs a rank's values are read through as ``tack.arrays.Concatenate`` (of its
#: boxes' runs and its halo, as ``_piece_set._MOST_IMPLICIT``); more are read through
#: a table of the parts' arrays (``_end_to_end``).
_MOST_RUNS = 32


def _in_runs(parts):
    """``parts`` (1-D arrays) as few arrays: each run of stored parts that abut in one
    buffer, in order (an AMR hierarchy's boxes of a level, as ``vtk_to_dataset`` and
    the sources make them), as one view of it (``tack.arrays._joined_view``)."""
    out, run = [], []

    def close():
        if run:
            out.append(run[0] if len(run) == 1 else arrays._joined_view(run))
            run.clear()

    for part in parts:
        buffer = getattr(part, "_buffer", None)
        root = getattr(buffer, "_root", None)
        if run and root is not None and root is getattr(run[-1]._buffer, "_root", None) \
                and buffer._start == run[-1]._buffer._start + run[-1].scalar_size \
                and part.dtype == run[-1].dtype:
            run.append(part)
            continue
        close()
        if root is None:
            out.append(part)
        else:
            run.append(part)
    close()
    return out


def _end_to_end(parts):
    """``parts`` as one array by id, read where they are: their runs (``_in_runs``)
    through ``tack.arrays.Concatenate`` where there are at most ``_MOST_RUNS``, else
    through a table of the parts' arrays (``box_set._box_table``, the box set's way
    with boxes that each hold their own array); copied only where a table cannot read
    them (a device whose kernels read no tables)."""
    from tack.dataset.box_set import _box_table

    runs = _in_runs(parts)
    if len(runs) == 1:
        return runs[0]
    if len(runs) <= _MOST_RUNS:
        return arrays.Concatenate(*runs)
    starts = np.concatenate([[0], np.cumsum([arrays.size_of(p) for p in parts])])
    table = _box_table(parts, starts)
    return table if table is not None else arrays._joined(parts)


class _Boxes:
    """Every rank's boxes, made once (collective) and kept on the hierarchy, a search
    structure (D1 of the AMR memory plan): the levels' bins over every box (a
    ``_HierarchySearch`` holding no values, its tables Tack arrays), each box's rank,
    this rank's boxes' global ids, each level's cell size and the box around this
    rank's boxes. Host arrays a box at most; the gathered images and the host tables
    are dropped once the search is made."""

    def __init__(self, amr, boxes, placed, dtype, device):
        from tack.dataset.algorithms._amr_probe import _HierarchySearch, _image_rows, _tables
        from tack.dataset.locator import _TOLERANCE

        world = amr.world
        rows = _image_rows(boxes) if boxes else np.zeros((0, 9))
        levels = np.asarray([level for level, _ in placed], np.int64)
        gathered = world._allgather([rows[levels == level] for level in range(amr.num_levels)])
        images = np.concatenate([part[level] for level in range(amr.num_levels)
                                 for part in gathered]).reshape(-1, 9)
        self.owner, self.mine = _owners(amr)
        scale, level_of, lo, hi = _finest(amr)
        span = hi.max(axis=0) - lo.min(axis=0)
        level_span = -(-span // scale)
        self.limits = level_span[:, :amr.dimension].max(axis=1)
        # Halos intersect boxes in logical index space. On a hierarchy whose
        # levels use different physical lattices, bound the difference between
        # actual and logical displacements by the range of their corner offsets.
        finest_step = images[0, 3:6] / scale[0]
        step = scale * finest_step
        self.spacings = np.abs(step)
        offset = (images[:, :3] - images[0, :3]) - (lo - lo[0]) * finest_step
        far = offset + (images[:, 3:6] - step[level_of]) * (images[:, 6:9] - 1)
        padding = np.maximum(offset, far).max(axis=0) - np.minimum(offset, far).min(axis=0)
        self.padding = float(padding[:amr.dimension].max())
        with device:
            self.search = _HierarchySearch(_tables(amr, boxes, rows=images, dtype=dtype),
                                           amr.dimension, dtype, device)
        #: The box around this rank's boxes, grown by the locator's tolerance (Routing's).
        self.box = None
        if boxes:
            own = images[self.mine]
            start = own[:, :3]
            end = start + (own[:, 6:9] - 1) * own[:, 3:6]
            lower = np.minimum(start, end).min(axis=0)
            upper = np.maximum(start, end).max(axis=0)
            grow = _TOLERANCE * float(np.linalg.norm(upper - lower))
            self.box = (lower - grow, upper + grow)


class _Sends:
    """What a rank sends another of its own values: its boxes' parts there (windows
    ``[lo, hi)`` of their level's cells), in box order, each read from its box's values
    by rows (x runs), then y, then z. Kept a part each (Tack arrays, and on the host
    each part's first element and row), never a row or a cell each: the gather finds a
    row's part by a binary search of the parts' first rows (``_gather_window_rows``)."""

    def __init__(self, lo, hi, box_lo, box_hi, cell_start, point_start, dimension):
        def i64(a):
            return tack.array(np.ascontiguousarray(np.asarray(a, np.int64).reshape(-1)),
                              tack.i64)

        lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
        self.count = len(lo)
        self.lo, self.hi = i64(lo), i64(hi)
        self.box_lo, self.box_hi = i64(box_lo), i64(box_hi)
        self.start = {0: i64(cell_start), 1: i64(point_start)}
        #: Per kind (0 cells, 1 points): each part's elements in a row, and its first
        #: element and first row (and the totals after the last), on the host; the
        #: firsts on the device too.
        self.width, self.at, self.rows_at, self.on = {}, {}, {}, {}
        for plus in (0, 1):
            extent = hi - lo + plus
            layers = extent[:, 2] if dimension == 3 else np.ones(len(lo), np.int64)
            rows = extent[:, 1] * layers
            self.width[plus] = extent[:, 0]
            self.at[plus] = np.concatenate([[0], np.cumsum(extent[:, 0] * rows)])
            self.rows_at[plus] = np.concatenate([[0], np.cumsum(rows)])
            self.on[plus] = (i64(self.at[plus]), i64(self.rows_at[plus]))
        self.cells, self.points = int(self.at[0][-1]), int(self.at[1][-1])

    def gather(self, src, points, first, count, element):
        """Elements ``[first, first + count)`` of the message: of the windows' points
        (``points``) or cells, read from ``src``, into a new array of ``element``."""
        out = tack.empty((count,), element)
        if count:
            plus = 1 if points else 0
            at, rows_at, width = self.at[plus], self.rows_at[plus], self.width[plus]

            def row_of(e):
                p = int(np.searchsorted(at, e, side="right")) - 1
                return int(rows_at[p] + (e - at[p]) // width[p])

            row0 = row_of(first)
            _gather_window_rows(src, *self.on[plus], self.count, self.lo, self.hi, self.box_lo,
                         self.box_hi, self.start[plus], plus, row0,
                         row_of(first + count - 1) - row0 + 1, first, count, out)
        return out


class _Layout:
    """What advecting through an AMR hierarchy over ranks with a halo of ``widths``
    (cells a level) needs that only its boxes decide, made once for those widths
    (collective) and kept on it, a search structure (D1 of the AMR memory plan): the
    mesh over the boxes this rank holds the values of (its own, then its halo's parts,
    by source rank and box: the tables it adds to ``_Boxes``' search are a box each),
    where each source's part of the halo starts, and what this rank sends each other
    (``_Sends``, a part each)."""

    def __init__(self, amr, every_box, boxes, dtype, device, widths):
        world = amr.world
        me = world.rank
        self.owner, self.mine = every_box.owner, every_box.mine
        cells, points = _sizes(amr)
        with device:
            first, second = _halo_pairs(amr, self.owner, widths, every_box.search)
        owner = self.owner
        d = amr.dimension
        every = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])
        # The parts of other ranks' boxes each rank holds: where they meet its boxes
        # grown by a cell (the pairs near a leaf, _halo_pairs).
        rank, box, part_lo, part_hi = _windows(amr, owner, first, second, widths)
        live = np.arange(3) < d
        part_cells = np.prod(np.maximum(part_hi - part_lo, 1), axis=1)
        part_points = np.prod(np.where(live, part_hi - part_lo + 1, 1), axis=1)
        cell_start = np.full(len(owner), -1, np.int64)
        point_start = np.full(len(owner), -1, np.int64)
        # This rank's own boxes first, whole, in its order; then its halo by source
        # rank, then box (the order _windows gives).
        cell_start[self.mine] = np.concatenate([[0], np.cumsum(cells[self.mine])[:-1]])
        point_start[self.mine] = np.concatenate([[0], np.cumsum(points[self.mine])[:-1]])
        own_cells = int(cells[self.mine].sum())
        own_points = int(points[self.mine].sum())
        win_lo, win_hi = every[:, 0].copy(), every[:, 1].copy()
        mine = np.flatnonzero(rank == me)
        mine = mine[np.lexsort((box[mine], owner[box[mine]]))]
        cell_start[box[mine]] = own_cells + np.concatenate(
            [[0], np.cumsum(part_cells[mine])[:-1]]).astype(np.int64)
        point_start[box[mine]] = own_points + np.concatenate(
            [[0], np.cumsum(part_points[mine])[:-1]]).astype(np.int64)
        win_lo[box[mine]], win_hi[box[mine]] = part_lo[mine], part_hi[mine]
        #: Per source rank, the boxes whose parts this rank receives, in order, and
        #: where that rank's cells and points start in the halo, and how many.
        self.receives = {}
        self.halo_from = {}
        cells_from = points_from = 0
        for r in range(world.size):
            from_r = owner[box[mine]] == r
            got = box[mine][from_r]
            if len(got):
                self.receives[r] = got
                c, p = int(part_cells[mine][from_r].sum()), int(part_points[mine][from_r].sum())
                self.halo_from[r] = (cells_from, c, points_from, p)
                cells_from += c
                points_from += p
        #: Per destination rank, what this rank sends it (_Sends).
        self.sends = {}
        for r in range(world.size):
            rows = np.flatnonzero((rank == r) & (owner[box] == me) & (r != me))
            if not len(rows):
                continue
            rows = rows[np.argsort(box[rows], kind="stable")]
            g = box[rows]
            with device:
                self.sends[r] = _Sends(part_lo[rows], part_hi[rows], every[g, 0], every[g, 1],
                                       cell_start[g], point_start[g], d)
        self.halo_cells = int(part_cells[mine].sum())
        self.halo_points = int(part_points[mine].sum())
        ncells = own_cells + self.halo_cells
        with device:
            self.mesh = _HierarchyMesh._over(every_box.search, cell_start, point_start,
                                             win_lo, win_hi, ncells, device)
            self.owner_on = tack.array(owner.astype(np.int32), tack.i32)
        self.box = every_box.box


class _AcrossRanks:
    """Build the local mesh and halo collectively for the particle routing rounds.
    Each rank holds its own boxes and the windows of its neighbours needed by a
    full integration step. All ranks locate points on the same level lattices.
    A whole step into the halo hands the particle to the owner for its next step.
    Kept on the hierarchy between calls, as search structures (D1 of the AMR memory
    plan, counted by ``tack.memory_info``, freed by ``release_search``): the boxes'
    search (``_Boxes``) and the layout of the last reach (``_Layout``), and each
    field's fastest speed and the halo received for it while its values are
    unchanged (written by Tack, on every rank)."""

    def __init__(self, amr, field):
        self.amr = amr
        self.field = field

    def __call__(self, origin, nothing, longest, unit="time"):
        from tack.dataset.algorithms._amr_probe import _image_rows
        from tack.dataset.algorithms._piece_set import _Same
        from tack.dataset.amr import _box_device
        from tack.dataset.partitioned import agree

        amr, field, world = self.amr, self.field, self.amr.world
        placed = list(amr)
        boxes = [box for _, box in placed]
        devices = {_box_device(box) for box in boxes}
        every_box = amr.__dict__.get("_advection_boxes")

        def metadata():
            if not boxes:
                return None
            valid = len(devices) == 1 and (every_box is not None or _image_rows(boxes) is not None)
            kinds = {(_velocity_kind(box, field), box.fields[field].unit) for box in boxes}
            if len(kinds) != 1:
                raise ValueError("AMR advection needs one velocity association and unit "
                                 "across its boxes")
            kind, unit = kinds.pop()
            return (valid, kind, str(boxes[0].dtype), boxes[0].origin, boxes[0].unit, unit)

        every = [info for info in agree(world, metadata) if info is not None]
        if not all(i[0] for i in every) or len({i[1:] for i in every}) != 1:
            raise NotImplementedError(
                "advection through an AMR hierarchy over ranks takes axis-aligned image "
                "boxes of one element type, origin and unit, one device a rank, and a "
                "velocity on points (linear) or cells, of one unit: advect its boxes as "
                "pieces (amr._as_pieces())")
        kind = every[0][1]
        frame = boxes[0] if boxes else nothing
        dtype = frame.dtype
        device = devices.pop() if boxes else frame.device
        device = device if isinstance(device, tack.Device) else tack.device(device)
        me = world.rank
        # The values and marks are the boxes' as Tack last wrote them: the fastest
        # speed among them is kept until any rank's change (one gather to agree).
        read = [[box.ghosts.cells, box.fields[field].values] for box in boxes]
        # Written outside Tack, no revision tells: nothing derived from them is kept.
        outside = bool(arrays._outside(read))
        token = object() if outside else (
            kind, _Same(a for pair in read for a in pair), arrays._revision(read))
        speeds = amr.__dict__.setdefault("_advection_speeds", {})
        own = None
        if unit == "time" and speeds.get(field, (None,))[0] != token:
            with device:
                own = _velocities(boxes, field, dtype)
                speeds[field] = (token, _fastest(_end_to_end(own)) if own else 0.0)
        layout = amr.__dict__.get("_advection_layout")
        kept = amr.__dict__.get("_advection_values", {}).get(field)
        # One gather: each rank's fastest speed and what it keeps (release_search
        # drops it on one rank alone, and making it is collective: every rank makes it
        # again where any lacks it), whether its values were written outside Tack,
        # and the widths of the halo it keeps for values unchanged since.
        told = world._allgather((speeds[field][1] if unit == "time" else 0.0,
                                 every_box is not None,
                                 None if layout is None else layout[0], outside,
                                 kept[0][1] if kept is not None and kept[0][0] == token
                                 else None))
        if not all(t[1] for t in told):
            # The boxes never change once a hierarchy is made: their tables are made on
            # the first call, as one process keeps its search (_amr_probe._search).
            every_box = amr._advection_boxes = _Boxes(amr, boxes, placed, dtype, device)
        reach = float(longest)
        if unit == "time":
            reach *= max(t[0] for t in told)
            if kind == "points":
                # Shape weights can extrapolate at the locator's face tolerance.
                reach *= (1 + 2 * float(shapes.HOLD_TOLERANCE)) ** amr.dimension
        widths = _widths(every_box.spacings, reach + every_box.padding,
                         amr.dimension, every_box.limits)
        # The layout of the last widths alone (a field's): another step or speed makes
        # it again rather than keeping every one.
        if not all(t[1] and t[2] == tuple(widths) for t in told):
            amr._advection_layout = (tuple(widths), _Layout(amr, every_box, boxes, dtype,
                                                            device, widths))
        layout = amr._advection_layout[1]
        # The halo received for values Tack wrote is kept, with the layout, until any
        # rank's change (a cache no larger than the data, reused call after call;
        # counted by tack.memory_info, freed by release_search). Written outside Tack,
        # no revision tells, and none is kept.
        values = amr.__dict__.setdefault("_advection_values", {})
        if all(t[1] and t[4] == tuple(widths) for t in told):
            mesh, velocity, joined_marks = values[field][1]
        else:
            values.pop(field, None)
            mesh, velocity, joined_marks = self._values(layout, boxes, field, kind, dtype,
                                                        device, own)
            if not any(t[3] for t in told):
                values[field] = ((token, tuple(widths)), (mesh, velocity, joined_marks))
        owner_on = layout.owner_on

        def owners(x):
            n = len(x)
            if not n or not boxes:
                return np.full(n, -1, np.int32), np.zeros(n, np.int32)
            with device:
                at = tack.empty((n,), tack.vec(3, dtype))
                tack.copyto(at, np.ascontiguousarray(x, dtype.numpy_dtype).reshape(-1, 3))
                ranks = tack.empty((n,), tack.i32)
                held = tack.empty((n,), tack.i32)
                _owners_of(mesh, at, owner_on, ranks, held)
            return ranks.numpy(), held.numpy()

        def holds(g, x):
            ranks, held = owners(x)
            return np.where(ranks == me, 1 + held, 0)

        self.pieces, self.fields, self.box = [frame], [field], layout.box
        self.holds, self.owners = holds, owners
        self.run = None if not boxes else {"mesh": mesh, "by_id": velocity,
                                           "ghosts": joined_marks}
        return self

    def _values(self, layout, boxes, field, kind, dtype, device, values):
        """The mesh with the rank's marks, the velocity by cell id and the marks
        (collective: the halo's are received). This rank's boxes' are read in place.
        The halo comes whole where it fits the room there is, else in rounds
        (``_rounds``): each rank sends each other a slice of what it sends in a
        round. In one round each source's marks and values are read as they arrive;
        in more, each slice is put into one array of the halo's marks and one of its
        values."""
        from tack import communication as tc

        world = self.amr.world
        me = world.rank
        marks = [box.ghosts.cells for box in boxes]
        points = kind == "points"
        element = None
        with device:
            if values is None:
                values = _velocities(boxes, field, dtype)
            own_marks = _end_to_end(marks) if marks else None
            own_values = _end_to_end(values) if values else None
            if values:
                width = arrays.width_of(values[0])
                scalar = arrays.dtype_of(values[0])
                element = tack.vec(width, scalar) if width else scalar
        size = (width or 1) * scalar.numpy_dtype.itemsize if values else 0
        sending = sum(s.cells + size * (s.points if points else s.cells)
                      for s in layout.sends.values())
        halo = layout.halo_cells + size * (layout.halo_points if points else layout.halo_cells)
        rounds = max(world._allgather(_rounds(sending, halo, device)))
        halo_marks = halo_values = None
        if rounds > 1:
            halo_n = layout.halo_points if points else layout.halo_cells
            with device:
                if layout.halo_cells:
                    halo_marks = tack.empty((layout.halo_cells,), tack.u8)
                if halo_n:
                    halo_values = tack.empty((halo_n,), element)
        blocks = tc.Blocks([device], world)
        for t in range(rounds):
            outgoing = {me: {}}
            with device:
                for rank, sends in layout.sends.items():
                    n = sends.points if points else sends.cells
                    m0, m1 = sends.cells * t // rounds, sends.cells * (t + 1) // rounds
                    v0, v1 = n * t // rounds, n * (t + 1) // rounds
                    message = {}
                    if m1 > m0:
                        message["marks"] = sends.gather(own_marks, False, m0, m1 - m0, tack.u8)
                    if v1 > v0:
                        message["values"] = sends.gather(own_values, points, v0, v1 - v0,
                                                         element)
                    if message:
                        outgoing[me][rank] = message
            received = blocks.exchange(outgoing)[me]
            with device:
                for source, (c0, c, p0, p) in layout.halo_from.items():
                    message = received.get(source, {})
                    if rounds == 1:                 # the source's whole part, as it is
                        if c:
                            _as_halo(message["marks"])
                            marks.append(message["marks"])
                        if values and (p if points else c):
                            values.append(message["values"])
                        continue
                    v0, n = (p0, p) if points else (c0, c)
                    if "marks" in message:
                        _put(message["marks"], halo_marks, c0 + c * t // rounds)
                    if "values" in message:
                        _put(message["values"], halo_values, v0 + n * t // rounds)
            outgoing = received = message = None       # this round's, let go
        with device:
            if halo_marks is not None:
                _as_halo(halo_marks)
                marks.append(halo_marks)
            if halo_values is not None:
                values.append(halo_values)
            joined_marks = _end_to_end(marks) if marks else tack.zeros((1,), tack.u8)
            mesh = layout.mesh.for_advection(joined_marks)
            velocity = None
            if values:
                joined = _end_to_end(values)
                velocity = _PointValues(joined) if kind == "points" else _CellValues(joined)
        return mesh, velocity, joined_marks


def across_ranks(amr, field, locator=None):
    """What ``_particles._rounds`` takes to advect through ``amr`` over its ranks
    (``_AcrossRanks``), after the same refusals as one process's."""
    if locator is not None:
        raise ValueError("an AMR hierarchy is searched by its levels' lattices: give it "
                         "no locator")
    if not isinstance(field, str):
        raise TypeError(f"advection through an AMR hierarchy takes the velocity by name, "
                        f"not a {type(field).__name__}")
    if amr.layers:
        raise NotImplementedError(
            "advection through an AMR hierarchy takes boxes without ghost layers: after "
            "ghost_cells, advect its boxes as pieces (amr._as_pieces())")
    return _AcrossRanks(amr, field)
