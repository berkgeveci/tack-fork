# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``clip`` of hexahedra whose points are numbered along the axes -- a structured
grid's, or an AMR box set's box by box -- with its new points numbered by their
edges' index rather than by sorting their edges' keys
(``docs/design/plans/structured-clip.md``, prototype).

The general path numbers the output's points as a sort of (low, high) edge keys
over every point use would number them: each used input point ``p``, then the
crossings on its edges to higher points. On such hexahedra a cell's edges are the
axes' (``p`` to ``p + 1``, ``p + nx``, ``p + nx * ny``, in increasing order), so
each point owns four slots in that order -- itself, then its crossings along +x,
+y and +z -- and the cells mark the slots they use as they write their pieces. A
scan over the points' slots numbers them: the general path's numbers, its points'
ends and weights, its cells in the same order, bit for bit, without keys, a sort
or a merge. Which slots are used is the cells' to say, as in the general path:
whether a corner is at the value is decided cell by cell (``_cell_case``)."""

import numpy as np

import tack
from tack.algorithms.scan import exclusive_scan
from tack.dataset.algorithms._common import _close, _crossing, _first_end
from tack.dataset.algorithms.clip import _case
from tack.dataset.carry import Interpolate, Pieces, carry
from tack.dataset.topology import UnstructuredTopology
from tack.runtime.dispatch import get_backend

__all__ = ["clip_structured", "steps_of"]

# Whether cut cells are written by a launch of their own: on GPUs (None), or always
# or never (a test takes the GPUs' way on the CPU).
_SPLIT = None
# Whether the cut cells are written in order of their kind of work (_cut_bins).
_BIN = True

# A hexahedron's corner k at offset (_VX[k], _VY[k], _VZ[k]) from its first.
_VX = tack.constant((0, 1, 1, 0, 0, 1, 1, 0), tack.i32)
_VY = tack.constant((0, 0, 1, 1, 0, 0, 1, 1), tack.i32)


@tack.device_class
class _FlatPositions:
    """A structured grid's positions, by point id."""

    def __init__(self, positions):
        self.positions = positions

    @tack.func
    def at(self, g, i, j, k, p):
        return self.positions[p]


@tack.device_class
class _BoxPositions:
    """A box set's positions by box and (i, j, k), as ``_BoxSetPoints.get`` gives them
    once it has found the box."""

    def __init__(self, positions):
        self.positions = positions

    @tack.func
    def at(self, g, i, j, k, p):
        return self.positions.get_box_ijk(g, [i, j, k])


def steps_of(data, groups):
    """How ``_slot_points`` reads ``data``'s positions where every cell is a
    hexahedron of a structured grid or of a box set's boxes; else None."""
    from tack.dataset import shapes
    from tack.dataset.box_set import BoxSetTopology
    from tack.dataset.topology import StructuredTopology

    topology = data.topology
    d = getattr(topology, "dimension", None)
    shape = shapes.Hexahedron if d == 3 else shapes.Quad
    if not groups or d not in (2, 3) or any(g.shape is not shape for g, _ in groups):
        return None
    if (isinstance(topology, StructuredTopology) and len(topology.point_dims) == d
            and hasattr(topology, "point_grids")):
        return _FlatPositions(data.geometry.values)
    if isinstance(topology, BoxSetTopology):
        positions = data.geometry.values
        if hasattr(positions, "get_box_ijk"):
            return _BoxPositions(positions)
    return None


@tack.func
def _edge_code(cells, c, ka, kb):
    """The slot of the crossing on the cell's edge from corner ``ka`` to ``kb``: four
    a point, its low end's, then 1, 2 or 3 for an edge along x, y or z."""
    pa = cells.point_id(c, ka)
    pb = cells.point_id(c, kb)
    axis = 2
    if _VX[ka] != _VX[kb]:
        axis = 0
    elif _VY[ka] != _VY[kb]:
        axis = 1
    return 4 * min(pa, pb) + 1 + axis


@tack.kernel
def _structured_counts(cells, values, value, invert, data, cases, remap, counts, kept_case,
                       kept_record, marks, hidden, split, cut, base, cut_count, g):
    # clip's _clip_counts, each cell's case and record kept for the emit pass, which
    # then reads no values; with ``split``, each cut cell's index in the group's
    # iteration space listed (``cut`` from ``base``, ``cut_count[g]`` of them).
    for c in cells:
        e = cells.entity_id(c)
        case, at = _case(cells, c, e, values, value, invert, cases, remap, marks, hidden)
        kept_case[e] = tack.u8(case)
        kept_record[e] = at
        counts[e] = _counts_of(cells, case, at, invert, data)
        full = (1 << cells.NUM_POINTS) - 1
        if split == 1 and case != 0 and case != full:
            slot = tack.atomic_add(cut_count, g, 1)
            cut[base + slot] = tack.i32(c[0] + cells.cx * (c[1] + cells.cy * c[2]))


@tack.func
def _counts_of(cells, case, at, invert, data):
    # clip's _cell_counts after its case: the cell's outputs of each kind.
    full = (1 << cells.NUM_POINTS) - 1
    n_cells = 0
    n_conn = 0
    n_records = 0
    n_centroids = 0
    n_members = 0
    whole = case == full if invert == 0 else case == 0
    dropped = case == 0 if invert == 0 else case == full
    if whole:
        n_cells = 1
        n_conn = cells.NUM_POINTS
    elif not dropped:
        shapes_left = data[at]
        at += 1
        for s in range(shapes_left):
            kind = data[at]
            count = data[at + 1]
            at += 2
            if kind == 0:
                n_centroids += 1
                n_members += count
            else:
                n_cells += 1
                n_conn += count
            at += count
    return [n_cells, n_conn, n_records, n_centroids, n_members]


@tack.func
def _emit_structured_cell(cells, c, e, first, kept_case, kept_record, invert, data, edges,
                          remap, whole_type, whole_order, types, offsets, connectivity,
                          sources, centroid_offsets, centroid_cells, members, flags, ncent,
                          skip_cut):
    # clip's _emit_cell from the case and record the counts kept, its crossings
    # written as their slots (below every centroid's placeholder: -(ncent + slot))
    # and the slots it uses marked.
    full = (1 << cells.NUM_POINTS) - 1
    case = tack.i32(kept_case[e])
    at = kept_record[e]
    cell = first[0]
    conn = first[1]
    centroid = first[3]
    member = first[4]
    whole = case == full if invert == 0 else case == 0
    dropped = case == 0 if invert == 0 else case == full
    if skip_cut == 1 and not whole:
        dropped = True              # written by _cut_emit, a launch of cut cells alone
    if whole:
        types[cell] = tack.u8(whole_type)
        offsets[cell] = conn
        sources[cell] = e
        for k in range(cells.NUM_POINTS):
            p = cells.point_id(c, whole_order[k])
            connectivity[conn] = p
            flags[4 * p] = tack.u8(1)
            conn += 1
    elif not dropped:
        shapes_left = data[at]
        at += 1
        for s in range(shapes_left):
            kind = data[at]
            count = data[at + 1]
            at += 2
            if kind == 0:
                centroid_offsets[centroid] = member
                centroid_cells[centroid] = e
                for k in range(count):
                    entry = data[at + k]
                    if entry < 8:
                        p = cells.point_id(c, remap[entry])
                        members[member] = p
                        flags[4 * p] = tack.u8(1)
                    else:
                        slot = _edge_code(cells, c, remap[edges[2 * (entry - 8)]],
                                          remap[edges[2 * (entry - 8) + 1]])
                        flags[slot] = tack.u8(1)
                        members[member] = -(ncent + slot)
                    member += 1
            else:
                types[cell] = tack.u8(kind)
                offsets[cell] = conn
                sources[cell] = e
                cell += 1
                for kk in range(count):
                    k = kk
                    if kind == 13:
                        k = 3 * (kk // 3) + (3 - kk % 3) % 3
                    if data[at + k] == 20:
                        connectivity[conn] = -(centroid + 1)     # resolved later
                    else:
                        entry = data[at + k]
                        if entry < 8:
                            p = cells.point_id(c, remap[entry])
                            connectivity[conn] = p
                            flags[4 * p] = tack.u8(1)
                        else:
                            slot = _edge_code(cells, c, remap[edges[2 * (entry - 8)]],
                                              remap[edges[2 * (entry - 8) + 1]])
                            flags[slot] = tack.u8(1)
                            connectivity[conn] = -(ncent + slot)
                    conn += 1
            at += count


@tack.kernel
def _structured_emit(cells, kept_case, kept_record, invert, data, edges, remap, whole_type,
                     whole_order, batch, batch_starts, local, types, offsets, connectivity,
                     sources, centroid_offsets, centroid_cells, members, flags, ncent,
                     skip_cut):
    for c in cells:
        e = cells.entity_id(c)
        _emit_structured_cell(cells, c, e, batch_starts[e // batch] + local[e], kept_case,
                              kept_record, invert, data, edges, remap, whole_type,
                              whole_order, types, offsets, connectivity, sources,
                              centroid_offsets, centroid_cells, members, flags, ncent,
                              skip_cut)


@tack.kernel
def _plane_counts(cells, values, value, invert, data, cases, remap, counts, kept_case,
                  kept_record, marks, hidden):
    # _structured_counts of quads (a 2D grid's, a 2D box set's): their cut cells
    # written with the others, a cell's (i, j) not listed.
    for c in cells:
        e = cells.entity_id(c)
        case, at = _case(cells, c, e, values, value, invert, cases, remap, marks, hidden)
        kept_case[e] = tack.u8(case)
        kept_record[e] = at
        counts[e] = _counts_of(cells, case, at, invert, data)


@tack.kernel
def _cut_bins(cells, cut, base, count, counts, keys):
    # Each listed cut cell's kind of work: the cells it makes (up to 7), and 8 more
    # where it makes a centroid point.
    for t in range(count):
        q = tack.i64(cut[base + t])
        c = [q % cells.cx, (q // cells.cx) % cells.cy, q // (cells.cx * cells.cy)]
        made = counts[cells.entity_id(c)]
        keys[t] = min(tack.i32(made[0]), 7) + (8 if made[3] > 0 else 0)


@tack.kernel
def _cut_emit(cells, cut, base, count, order, ordered, kept_case, kept_record, invert, data,
              edges, remap, whole_type, whole_order, batch, batch_starts, local, types,
              offsets, connectivity, sources, centroid_offsets, centroid_cells, members, flags,
              ncent):
    # The group's cut cells alone (``cut[base:base + count]``, each by its index in
    # the group's iteration space; with ``ordered``, in ``order``, by their kind of
    # work), so a GPU's SIMD groups run their table walks together rather than
    # beside cells kept whole or dropped, or of other lengths.
    for t in range(count):
        u = tack.i64(order[t]) if ordered == 1 else t
        q = tack.i64(cut[base + u])
        c = [q % cells.cx, (q // cells.cx) % cells.cy, q // (cells.cx * cells.cy)]
        e = cells.entity_id(c)
        _emit_structured_cell(cells, c, e, batch_starts[e // batch] + local[e], kept_case,
                              kept_record, invert, data, edges, remap, whole_type,
                              whole_order, types, offsets, connectivity, sources,
                              centroid_offsets, centroid_cells, members, flags, ncent, 0)


@tack.kernel
def _slot_counts(flags, counts):
    # Each point's used slots.
    for p in range(counts.shape[0] - 1):
        counts[p] = (tack.i32(flags[4 * p]) + tack.i32(flags[4 * p + 1])
                     + tack.i32(flags[4 * p + 2]) + tack.i32(flags[4 * p + 3]))


@tack.kernel
def _decode(entries, flags, starts, ncent):
    # Input points and crossings' slots to their output numbers; the centroids'
    # placeholders stay.
    for i in range(entries.shape[0]):
        e = entries[i]
        if e >= 0:
            entries[i] = starts[e]
        elif e < -ncent:
            slot = -e - ncent
            p = slot // 4
            r = starts[p]
            for t in range(slot % 4):
                r += tack.i32(flags[4 * p + t])
            entries[i] = r


@tack.kernel
def _slot_points(grid, where, flags, starts, values, value, ends, weights):
    # Each used slot's point, over a group of same-shaped boxes' points (a box's
    # strides known, no search): an input point itself, or a crossing interpolated
    # from its end first by position, as the general path's _resolve_points does.
    for p in grid:
        g = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        i = p[0]
        j = p[1]
        a = grid.point_start[g] + i + grid.nx * (j + grid.ny * k)
        r = starts[a]
        if flags[4 * a] == 1:
            ends[r] = [a, a]
            weights[r] = 0.0
            r += 1
        for axis in range(3):
            if flags[4 * a + 1 + axis] == 1:
                di = 1 if axis == 0 else 0
                dj = 1 if axis == 1 else 0
                dk = 1 if axis == 2 else 0
                b = a + di + grid.nx * (dj + grid.ny * dk)
                xa = where.at(g, i, j, k, a)
                xb = where.at(g, i + di, j + dj, k + dk, b)
                lo = a
                hi = b
                if not _first_end(xa, xb, a, b):
                    lo = b
                    hi = a
                ends[r] = [lo, hi]
                weights[r] = _crossing(value, values[lo], values[hi])
                r += 1


def clip_structured(data, groups, values, value, invert, marks, hidden, idt, odt, precision,
                    fields, steps):
    """``clip``'s general path's output (its cells, points, ends and weights, in its
    order), its new points numbered by their edges' slots (the module's docstring)."""
    import importlib

    general = importlib.import_module("tack.dataset.algorithms.clip")

    n = data.num_cells
    batch = general._OFFSET_BATCH
    nb = -(-n // batch)
    batch_totals = tack.empty((nb,), tack.vec(general._KINDS, tack.i32))
    counts = tack.empty((n,), tack.vec(general._KINDS, tack.u8))
    kept_case = tack.empty((n,), tack.u8)
    kept_record = tack.empty((n,), tack.i32)
    # On a GPU the cut cells are written by a launch of their own (_cut_emit).
    split = int(get_backend().supports_workgroups if _SPLIT is None else _SPLIT)
    # Quads: their cut cells with the others, everywhere (a 2D clip is a small one).
    plane = data.topology.dimension == 2
    split = 0 if plane else split
    cut = tack.empty((n if split else 1,), tack.i32)
    cut_count = tack.zeros((len(groups),), tack.i32)
    bases = np.concatenate([[0], np.cumsum([g.count for g, _ in groups])]).astype(np.int64)
    for k, (group, (table, cases, _, remap, _, _)) in enumerate(groups):
        if plane:
            _plane_counts(group.view(), values, float(value), invert, table, cases, remap,
                          counts, kept_case, kept_record, marks, hidden)
        else:
            _structured_counts(group.view(), values, float(value), invert, table, cases,
                               remap, counts, kept_case, kept_record, marks, hidden, split,
                               cut, int(bases[k]) if split else 0, cut_count, k)
    cuts = cut_count.numpy() if split else None
    orders = {}
    if split and _BIN:
        # Each group's cut cells by their kind of work (_cut_bins, a stable sort).
        from tack.algorithms import argsort

        for k, (group, _) in enumerate(groups):
            if cuts[k]:
                keys = tack.empty((int(cuts[k]),), tack.i32)
                _cut_bins(group.view(), cut, int(bases[k]), int(cuts[k]), counts, keys)
                orders[k] = argsort(keys)
    local = tack.empty((n,), tack.vec(general._KINDS, tack.u16))
    general._batch_offsets(counts, local, batch_totals, n, batch)
    del counts
    batch_starts = tack.empty((nb,), tack.vec(general._KINDS, odt))
    if nb <= general._SERIAL_KINDS:
        sums = tack.empty((1,), tack.vec(general._KINDS, odt))
        general._scan_kinds(batch_totals, batch_starts, sums, nb)
        totals = [int(v) for v in sums.numpy().reshape(-1)]
    else:
        totals = []
        scanned = tack.empty((nb,), odt)
        for kind in range(general._KINDS):
            general._split_counts(batch_totals, kind, scanned)
            totals.append(exclusive_scan(scanned, scanned, nb))
            general._set_kind(scanned, kind, batch_starts)
        del scanned
    del batch_totals
    n_cells, n_conn, _, n_centroids, n_members = totals

    types = tack.empty((n_cells,), tack.u8)
    offsets = tack.zeros((n_cells + 1,), odt)
    connectivity = tack.empty((n_conn,), odt)
    sources = tack.empty((n_cells,), idt)
    centroid_offsets = tack.empty((n_centroids + 1,), odt)
    centroid_cells = tack.empty((n_centroids,), idt)
    members = tack.empty((n_members,), odt)
    num_points = data.num_points
    flags = tack.zeros((4 * num_points,), tack.u8)
    unordered = tack.zeros((1,), tack.i32)
    for k, (group, (table, cases, edges, remap, whole_type, whole_order)) in enumerate(groups):
        _structured_emit(group.view(), kept_case, kept_record, invert, table, edges, remap,
                         whole_type, whole_order, batch, batch_starts, local, types, offsets,
                         connectivity, sources, centroid_offsets, centroid_cells, members,
                         flags, n_centroids, split)
        if split and cuts[k]:
            _cut_emit(group.view(), cut, int(bases[k]), int(cuts[k]),
                      orders.get(k, unordered), int(k in orders), kept_case,
                      kept_record, invert, table, edges, remap, whole_type, whole_order,
                      batch, batch_starts, local, types, offsets, connectivity, sources,
                      centroid_offsets, centroid_cells, members, flags, n_centroids)
    del batch_starts, local, kept_case, kept_record, cut
    _close(offsets, n_cells, n_conn)
    _close(centroid_offsets, n_centroids, n_members)

    slots = tack.empty((num_points + 1,), tack.i32)
    _slot_counts(flags, slots)
    starts = slots if odt == tack.i32 else tack.empty((num_points + 1,), odt)
    count = exclusive_scan(slots, starts, num_points, close=True)
    del slots
    if n_conn:
        _decode(connectivity, flags, starts, n_centroids)
    if n_members:
        _decode(members, flags, starts, n_centroids)
    ends = tack.empty((count,), tack.vec(2, idt))
    weights = tack.empty((count,), precision)
    if count:
        from tack.dataset.algorithms.project import _GridPoints

        for grid in data.topology.point_grids():
            _slot_points(_GridPoints(*grid), steps, flags, starts, values, float(value), ends,
                         weights)
    del flags, starts
    if n_conn:
        general._centroid_entries(connectivity, count)
    out = UnstructuredTopology(types, offsets, connectivity, num_points=count + n_centroids)
    points = Interpolate(ends, weights, averages=(centroid_offsets, members),
                         average_cells=centroid_cells)
    return carry(data, out, points=points, cells=Pieces(sources), fields=fields)

