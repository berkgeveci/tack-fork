# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``clip`` of hexahedra (or quads) whose points are numbered along the axes -- a
structured grid's, or an AMR box set's box by box -- with its new points numbered
by their edges' index rather than by sorting their edges' keys
(``docs/design/plans/structured-clip.md``, #573).

The general path numbers the output's points as a sort of (low, high) edge keys
over every point use would number them: each used input point ``p``, then the
crossings on its edges to higher points. On such hexahedra a cell's edges are the
axes' (``p`` to ``p + 1``, ``p + nx``, ``p + nx * ny``, in increasing order), so
each point owns four slots in that order -- itself, then its crossings along +x,
+y and +z -- and each cell records its own slot uses as it writes its pieces.
Each point gathers its incident cells' marks. A scan numbers the slots in the
general path's order, with identical point ends, weights and cell connectivity.
A cell records the slots its own snapping decision uses (``_cell_case``)."""

import numpy as np

import tack
from tack.algorithms.scan import exclusive_scan
from tack.dataset import _clip_tables as tables
from tack.dataset.algorithms._common import _close, _crossing, _first_end, _table
from tack.dataset.algorithms._refine import _left_out
from tack.dataset.algorithms.clip import _case, _near, _span_case
from tack.dataset.carry import Interpolate, Pieces, carry
from tack.dataset.topology import UnstructuredTopology
from tack.runtime.dispatch import get_backend

__all__ = ["clip_structured", "range_tables", "steps_of", "structured_parts"]

# Whether cut cells are written by a launch of their own: on GPUs (None), or always
# or never (a test takes the GPUs' way on the CPU).
_SPLIT = None
# Whether the cut cells are written in order of their kind of work (_cut_bins).
_BIN = True


def _entry_slots():
    """Map each hex table entry to its owner corner, slot at that corner, and bit
    in a cell's mark word. Quads share the bottom four corners and edges."""
    # Each corner's local index is x + 2*y + 4*z. An edge changes one bit.
    xyz = (0, 1, 3, 2, 4, 5, 7, 6)
    owners = list(range(8))
    slots = [0] * 8
    edges = tables.EDGES[12]
    for a, b in zip(edges[::2], edges[1::2]):
        owners.append(a if xyz[a] < xyz[b] else b)
        slots.append((xyz[a] ^ xyz[b]).bit_length())
    marks = [1 << (4 * xyz[c] + slot) for c, slot in zip(owners, slots)]
    return tuple(tack.constant(tuple(v), tack.i32) for v in (owners, slots, marks))


_ENTRY_CORNER, _ENTRY_SLOT, _ENTRY_MARK = _entry_slots()


@tack.device_class
class _FlatPositions:
    """Positions indexed by the topology's flat point ids."""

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
    if isinstance(topology, StructuredTopology) and len(topology.point_dims) == d:
        return _FlatPositions(data.geometry.values)
    if isinstance(topology, BoxSetTopology):
        positions = data.geometry.values
        if getattr(positions, "_box_cells", None) is topology.box_cells:
            return _BoxPositions(positions)
        return _FlatPositions(positions)
    return None


@tack.func
def _entry_id(cells, c, entry, ncent):
    """An input point id, or a crossing's slot below the centroid placeholders."""
    p = cells.point_id(c, _ENTRY_CORNER[entry])
    if entry < 8:
        return p
    return -(ncent + 4 * tack.i64(p) + _ENTRY_SLOT[entry])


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
def _emit_structured_cell(cells, c, e, first, kept_case, records, invert, data, whole_type,
                          types, offsets, connectivity, sources, centroid_offsets,
                          centroid_cells, members, ncent):
    # Read this cell's record before reusing its storage for the slots it uses:
    # four bits per corner in x-fastest order (point, +x, +y, +z).
    full = (1 << cells.NUM_POINTS) - 1
    case = tack.i32(kept_case[e])
    at = records[e]
    cell = first[0]
    conn = first[1]
    centroid = first[3]
    member = first[4]
    marks = 0
    whole = case == full if invert == 0 else case == 0
    dropped = case == 0 if invert == 0 else case == full
    if whole:
        types[cell] = tack.u8(whole_type)
        offsets[cell] = conn
        sources[cell] = e
        for k in range(cells.NUM_POINTS):
            connectivity[conn + k] = cells.point_id(c, k)
        marks = 0x11111111  # The point at each corner (only four are read for quads).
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
                    members[member] = _entry_id(cells, c, entry, ncent)
                    marks = marks | _ENTRY_MARK[entry]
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
                    entry = data[at + k]
                    if entry == 20:
                        connectivity[conn] = -(centroid + 1)
                    else:
                        connectivity[conn] = _entry_id(cells, c, entry, ncent)
                        marks = marks | _ENTRY_MARK[entry]
                    conn += 1
            at += count
    records[e] = marks


@tack.kernel
def _structured_emit(cells, kept_case, records, invert, data, whole_type, batch, batch_starts,
                     local, types, offsets, connectivity, sources, centroid_offsets,
                     centroid_cells, members, ncent, skip_cut):
    for c in cells:
        e = cells.entity_id(c)
        case = tack.i32(kept_case[e])
        if skip_cut == 0 or case == 0 or case == (1 << cells.NUM_POINTS) - 1:
            _emit_structured_cell(cells, c, e, batch_starts[e // batch] + local[e], kept_case,
                                  records, invert, data, whole_type, types, offsets,
                                  connectivity, sources, centroid_offsets, centroid_cells,
                                  members, ncent)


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


# ── A range in one pass (isovolume) ─────────────────────────────────

# How far below the range's upper end a cell's corners must all be, as a fraction
# of their span below it, for the lower end's clip to be the range's: then no point
# of its pieces is near enough the upper end for the upper clip to take it as at
# the value (``clip._AT_VALUE``, a millionth), which would cut the piece there.
_CLEAR_OF_UPPER = tack.constant(1e-5)


@tack.func
def _range_mode(cells, corner, lo, hi):
    """Which clip of a range's two gives a cell's part of it, as isovolume's two
    clips (at ``lo``, then below ``hi``) would, from its corners' values: 0, the
    lower end's, where every corner is clear below ``hi`` (``_CLEAR_OF_UPPER``), so
    the upper clip keeps its pieces whole; 1, the upper end's, where every corner is
    at least ``lo``, so the lower clip keeps the cell whole; 2, both, for the second
    stage (corners below ``lo`` and above or near ``hi``, or a NaN)."""
    least = corner[0]
    most = corner[0]
    low = 1
    high = 1
    for k in range(cells.NUM_POINTS):
        v = corner[k]
        if not v >= lo:
            low = 0
        if not v <= hi:
            high = 0
        least = min(least, v)
        most = max(most, v)
    mode = 2
    if high == 1:
        margin = (hi - min(least, lo)) * _CLEAR_OF_UPPER
        # A lower-clip centroid averages up to eight values in the field's
        # precision. Its rounding error also depends on their magnitude,
        # particularly for a narrow range far from zero.
        rounding = _near(max(abs(least), abs(most)))
        if hi - most > margin + rounding and hi - lo > margin:
            mode = 0
    if mode == 2 and low == 1:
        mode = 1
    return mode


@tack.func
def _extremes(cells, corner):
    least = corner[0]
    most = corner[0]
    for k in range(1, cells.NUM_POINTS):
        least = min(least, corner[k])
        most = max(most, corner[k])
    return least, most


@tack.func
def _corner_case(cells, corner, value, invert):
    """clip's ``_cell_case`` from the corners' values, read once already."""
    full = (1 << cells.NUM_POINTS) - 1
    below = 1
    over = 1
    span = abs(corner[0] - value) * 0
    least = span
    for k in range(cells.NUM_POINTS):
        v = corner[k]
        if not v < value:
            below = 0
        if not v > value:
            over = 0
        a = abs(v - value)
        if a - a == 0:
            span = max(span, a)
        least = a if k == 0 else min(least, a)
    case = 0
    at = 0
    if (below == 1 or over == 1) and least > _near(span):
        if over == 1:
            case = full
    else:
        case, at = _span_case(cells, corner, value, invert, full)
    return case, at


@tack.func
def _ranged_case(cells, c, e, values, lo, hi, cases, base_hi, remap, marks, hidden):
    """A cell's mode (``_range_mode``), its clip's ``invert``, its case and its record
    in both ends' tables end to end (``range_tables``, the upper end's cases from
    ``base_hi``), its corners read once. A hidden or refined cell is dropped by
    either clip: mode 0."""
    full = (1 << cells.NUM_POINTS) - 1
    mode = 0
    invert = 0
    case = 0
    at = 0
    if not _left_out(marks, hidden, e):
        corner = tack.local_array_like(values, 8)
        for k in range(cells.NUM_POINTS):
            corner[k] = values[cells.point_id(c, remap[k])]
        mode = _range_mode(cells, corner, lo, hi)
        invert = 1 if mode == 1 else 0
        value = hi if mode == 1 else lo
        # Most cells lie clear to one side of their end: no corner within _near of
        # its span, which the extremes tell (modes 0 and 1 have no NaN).
        least, most = _extremes(cells, corner)
        if mode != 2 and most < value and value - most > _near(value - least):
            case = 0
        elif mode != 2 and least > value and least - value > _near(most - value):
            case = full
        else:
            case, at = _corner_case(cells, corner, value, invert)
    base = base_hi if mode == 1 else 0
    record = cases[base + case]
    if at != 0:
        snapped = cases[base + (1 << cells.NUM_POINTS) + ((case << cells.NUM_POINTS) | at)]
        if snapped >= 0:
            record = snapped
    return mode, invert, case, record


def range_tables(shape_id):
    """A shape's clip tables of both ends of a range, end to end: ``(data, cases,
    base)``, the lower end's records and cases (``clip._data``, ``clip._cases``) and
    then the upper end's (``inside``), whose cases start at ``base`` and point past
    the lower end's records."""
    import importlib

    general = importlib.import_module("tack.dataset.algorithms.clip")
    table, remap = general._TABLE_OF.get(shape_id, (shape_id, None))
    n = len(remap) if remap else {9: 4, 12: 8}[table]
    lower = general._data(False)

    def cases():
        upper = general._cases(True, table, n)
        return np.concatenate([general._cases(False, table, n),
                               np.where(upper >= 0, upper + len(lower), -1)])

    data = _table(("clip range data",), lambda: np.concatenate([lower, general._data(True)]))
    both = _table(("clip range cases", table), cases)
    return data, both, len(general._cases(False, table, n))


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
              whole_type, batch, batch_starts, local, types, offsets, connectivity, sources,
              centroid_offsets, centroid_cells, members, ncent):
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
                              kept_record, invert, data, whole_type, types, offsets,
                              connectivity, sources, centroid_offsets, centroid_cells,
                              members, ncent)


@tack.func
def _row_marks(cell_marks, base, i, cx, shift):
    # The point can be the low-x or high-x corner of the cells in this row.
    bits = 0
    if i < cx:
        bits = cell_marks[base] >> shift
    if i > 0:
        bits = bits | (cell_marks[base - 1] >> (shift + 4))
    return bits


@tack.func
def _layer_marks(grid, cell_marks, base, i, j, shift):
    bits = 0
    if j < grid.cy:
        bits = _row_marks(cell_marks, base, i, grid.cx, shift)
    if j > 0:
        bits = bits | _row_marks(cell_marks, base - grid.cx, i, grid.cx, shift + 8)
    return bits


@tack.kernel
def _slot_counts(grid, cell_marks, flags, counts):
    # Each point gathers its nibble from the incident cells in its own box.
    for p in grid:
        g = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        base = grid.cell_start[g] + p[0] + grid.cx * (p[1] + grid.cy * k)
        bits = 0
        if k < grid.cz:
            bits = _layer_marks(grid, cell_marks, base, p[0], p[1], 0)
        if k > 0:
            bits = bits | _layer_marks(grid, cell_marks, base - grid.cx * grid.cy,
                                       p[0], p[1], 16)
        mask = bits & 15
        a = grid.point_start[g] + p[0] + grid.nx * (p[1] + grid.ny * k)
        flags[a] = tack.u8(mask)
        counts[a] = (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + (mask >> 3)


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
                r += (tack.i32(flags[p]) >> t) & 1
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
        mask = tack.i32(flags[a])
        if mask & 1:
            ends[r] = [a, a]
            weights[r] = 0.0
            r += 1
        for axis in range(3):
            if mask & (2 << axis):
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


@tack.kernel
def _ranged_slot_points(grid, where, flags, starts, values, lo, hi, lo_cut, ends, weights):
    # _slot_points of a range: a crossing is at the upper end where both its edge's
    # ends are at least the lower (only an upper-end clip cuts such an edge), else
    # at the lower. ``lo_cut`` is ``lo`` in the values' precision, as the cell pass
    # (`_range_mode`, in a kernel with no array of positions) compares it: here the
    # positions may be f64, which would make ``lo`` f64 and put a point at exactly
    # f32(lo) below it. The weights keep ``lo``, as the clips' do.
    for p in grid:
        g = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        i = p[0]
        j = p[1]
        a = grid.point_start[g] + i + grid.nx * (j + grid.ny * k)
        r = starts[a]
        mask = tack.i32(flags[a])
        if mask & 1:
            ends[r] = [a, a]
            weights[r] = 0.0
            r += 1
        for axis in range(3):
            if mask & (2 << axis):
                di = 1 if axis == 0 else 0
                dj = 1 if axis == 1 else 0
                dk = 1 if axis == 2 else 0
                b = a + di + grid.nx * (dj + grid.ny * dk)
                xa = where.at(g, i, j, k, a)
                xb = where.at(g, i + di, j + dj, k + dk, b)
                first = a
                last = b
                if not _first_end(xa, xb, a, b):
                    first = b
                    last = a
                ends[r] = [first, last]
                upper = values[a] >= lo_cut and values[b] >= lo_cut
                weights[r] = _crossing(hi if upper else lo, values[first], values[last])
                r += 1


def clip_structured(data, groups, values, value, invert, marks, hidden, idt, odt, precision,
                    fields, steps):
    """``clip``'s general path's output (its cells, points, ends and weights, in its
    order), its new points numbered by their edges' slots (the module's docstring)."""
    out, points, sources = structured_parts(data, groups, values, value, invert, marks, hidden,
                                            idt, odt, precision, steps)
    return carry(data, out, points=points, cells=Pieces(sources), fields=fields)


def structured_parts(data, groups, values, value, invert, marks, hidden, idt, odt, precision,
                     steps):
    """``clip_structured``'s output before its fields are carried: ``(topology,
    points, sources)``."""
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
                del keys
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
    unordered = tack.zeros((1,), tack.i32)
    for k, (group, (table, _, _, _, whole_type, _)) in enumerate(groups):
        _structured_emit(group.view(), kept_case, kept_record, invert, table, whole_type, batch,
                         batch_starts, local, types, offsets, connectivity, sources,
                         centroid_offsets, centroid_cells, members, n_centroids, split)
        if split and cuts[k]:
            _cut_emit(group.view(), cut, int(bases[k]), int(cuts[k]), orders.get(k, unordered),
                      int(k in orders), kept_case, kept_record, invert, table, whole_type, batch,
                      batch_starts, local, types, offsets, connectivity, sources,
                      centroid_offsets, centroid_cells, members, n_centroids)
    del batch_starts, local, kept_case, cut, orders
    _close(offsets, n_cells, n_conn)
    _close(centroid_offsets, n_centroids, n_members)

    from tack.dataset.algorithms.project import _GridPoints

    grids = [_GridPoints(*grid) for grid in data.topology.point_grids()]
    flags = tack.empty((num_points,), tack.u8)
    slots = tack.empty((num_points + 1,), tack.i32)
    # Emission replaced every record offset with the marks of that cell.
    for grid in grids:
        _slot_counts(grid, kept_record, flags, slots)
    del kept_record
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
        for grid in grids:
            _slot_points(grid, steps, flags, starts, values, float(value), ends, weights)
    del flags, starts
    if n_conn:
        general._centroid_entries(connectivity, count)
    out = UnstructuredTopology(types, offsets, connectivity, num_points=count + n_centroids)
    points = Interpolate(ends, weights, averages=(centroid_offsets, members),
                         average_cells=centroid_cells)
    return out, points, sources
