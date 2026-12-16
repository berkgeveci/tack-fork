# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``isovolume`` of hexahedra (or quads) numbered along the axes -- a structured
grid's, an AMR box set's -- in one pass over the cells, where it clipped twice
(``docs/design/plans/structured-clip.md``, D5; #573).

Isovolume is a clip at the range's lower end and then, of what that keeps, a clip
below its upper end. Per cell, one of the two does all the work:

- **Every corner clear below the upper end:** the upper clip keeps every piece of
  the lower one whole, so the cell's part is the lower clip's (mode 0).
- **Every corner at or above the lower end:** the lower clip keeps the cell whole,
  so its part is the upper clip's (mode 1).
- **Neither** (corners below the lower end and above, or near, the upper; or a
  NaN): the lower clip's pieces, clipped at the upper end afterwards (mode 2).

One structured pass (``_first_pass``) clips each cell at its end through both
ends' tables, and numbers the crossings by their edges' slots: a slot's crossing
is at the upper end where both its edge's ends are at or above the lower end,
since only an upper clip cuts such an edge, and at the lower otherwise. Mode-2
cells are written last, and their points numbered apart: the slots the other
cells use are numbered first (the main points), and the others mode-2 cells use
(the B-only points) separately. So the cells that stay are a prefix of the
output whose point ids are final already, and nothing copies or renumbers them.

Only mode-2 cells' pieces, a thin layer where the field crosses the whole range
within a cell, are clipped again (``_second_stage``): a small dataset of them and
the points they use, carried from the input, through ``clip``'s general path at
the upper end. Its points join the output after the main ones: a main point as
itself; a crossing on a grid edge as the main slot a mode-1 neighbour made there,
if it did; a B-only point by its row; a crossing between two grid points by a
row between them; and the rest -- crossings beside a lower-end crossing or
centroid, kept centroids -- with the values the two clips give them, placed by
the final carry's ``exact``. One carry from the input makes the output, its
arrays the first pass's, which keep room for the second stage's cells. Each
cell's part is the two clips', point for point and bit for bit; the cells and
points are in another order."""

import importlib

import numpy as np

import tack
from tack import arrays
from tack.algorithms import argsort, unique
from tack.algorithms.scan import exclusive_scan
from tack.dataset import ids
from tack.dataset.algorithms._clip_structured import (
    _counts_of,
    _cut_bins,
    _emit_structured_cell,
    _ranged_case,
    _ranged_slot_points,
    range_tables,
    steps_of,
)
from tack.dataset.algorithms._common import (
    _close,
    _converted,
    _crossing,
    _first_end,
    _floating_dtype,
)
from tack.dataset.algorithms._refine import _masks
from tack.dataset.carry import Interpolate, Pieces, _point_values, carry
from tack.dataset.spaces import H1, Values
from tack.dataset.topology import UnstructuredTopology
from tack.runtime.dispatch import get_backend

__all__ = ["isovolume_structured"]

# The corner at each position of a cell's slot marks (x fastest): the marks' order
# (``_clip_structured._entry_slots``) is its own inverse.
_AT_POSITION = tack.constant((0, 1, 3, 2, 4, 5, 7, 6), tack.i32)


def _structured():
    return importlib.import_module("tack.dataset.algorithms._clip_structured")


def _general():
    return importlib.import_module("tack.dataset.algorithms.clip")


# ── The first pass ──────────────────────────────────────────────────

@tack.func
def _cell_counts(cells, c, e, values, lo, hi, data, cases, base_hi, remap, counts, kept_case,
                 kept_record, modes, marks, hidden):
    # A cell's mode, case and record kept; its counts, or none for a mode-2 cell,
    # which is written after the others (counted then, from its case and record).
    mode, invert, case, at = _ranged_case(cells, c, e, values, lo, hi, cases, base_hi, remap,
                                          marks, hidden)
    kept_case[e] = tack.u8(case)
    kept_record[e] = at
    modes[e] = tack.u8(mode)
    if mode == 2:
        counts[e] = [0, 0, 0, 0, 0]
    else:
        counts[e] = _counts_of(cells, case, at, invert, data)
    return mode, case


@tack.kernel
def _counts1(cells, values, lo, hi, data, cases, base_hi, remap, counts, kept_case, kept_record,
             modes, marks, hidden, split, cut, base, cut_count, g):
    for c in cells:
        e = cells.entity_id(c)
        mode, case = _cell_counts(cells, c, e, values, lo, hi, data, cases, base_hi, remap,
                                  counts, kept_case, kept_record, modes, marks, hidden)
        full = (1 << cells.NUM_POINTS) - 1
        if split == 1 and mode != 2 and case != 0 and case != full:
            slot = tack.atomic_add(cut_count, g, 1)
            cut[base + slot] = tack.i32(c[0] + cells.cx * (c[1] + cells.cy * c[2]))


@tack.kernel
def _plane_counts1(cells, values, lo, hi, data, cases, base_hi, remap, counts, kept_case,
                   kept_record, modes, marks, hidden):
    for c in cells:
        e = cells.entity_id(c)
        _cell_counts(cells, c, e, values, lo, hi, data, cases, base_hi, remap, counts,
                     kept_case, kept_record, modes, marks, hidden)


@tack.kernel
def _count2(cells, modes, count, g):
    for c in cells:
        if modes[cells.entity_id(c)] == 2:
            tack.atomic_add(count, g, 1)


@tack.kernel
def _list2(cells, modes, out, count):
    for c in cells:
        if modes[cells.entity_id(c)] == 2:
            out[tack.atomic_add(count, 0, 1)] = tack.i32(c[0] + cells.cx * (c[1] + cells.cy * c[2]))


@tack.kernel
def _list2_plane(cells, modes, out, count):
    for c in cells:
        if modes[cells.entity_id(c)] == 2:
            out[tack.atomic_add(count, 0, 1)] = tack.i32(c[0] + cells.cx * c[1])


@tack.kernel
def _gathered(values, order, out):
    for i in range(out.shape[0]):
        out[i] = values[order[i]]


@tack.kernel
def _b_counts(cells, cell_list, base, kept_case, kept_record, data, out):
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, (q // cells.cx) % cells.cy, q // (cells.cx * cells.cy)]
        e = cells.entity_id(c)
        out[base + t] = _counts_of(cells, tack.i32(kept_case[e]), kept_record[e], 0, data)


@tack.kernel
def _b_counts_plane(cells, cell_list, base, kept_case, kept_record, data, out):
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, q // cells.cx]
        e = cells.entity_id(c)
        out[base + t] = _counts_of(cells, tack.i32(kept_case[e]), kept_record[e], 0, data)


@tack.kernel
def _emit1(cells, kept_case, records, modes, data, whole_type, batch, batch_starts, local,
           types, offsets, connectivity, sources, centroid_offsets, centroid_cells, members,
           ncent, skip_cut):
    # The cells that stay (not mode 2), in order; with ``skip_cut``, those kept
    # whole or dropped, the cut ones written by _cut_emit1.
    for c in cells:
        e = cells.entity_id(c)
        mode = tack.i32(modes[e])
        case = tack.i32(kept_case[e])
        if mode != 2 and (skip_cut == 0 or case == 0 or case == (1 << cells.NUM_POINTS) - 1):
            _emit_structured_cell(cells, c, e, batch_starts[e // batch] + local[e], kept_case,
                                  records, 1 if mode == 1 else 0, data, whole_type, types,
                                  offsets, connectivity, sources, centroid_offsets,
                                  centroid_cells, members, ncent)


@tack.kernel
def _cut_emit1(cells, cut, base, count, order, ordered, kept_case, kept_record, modes, data,
               whole_type, batch, batch_starts, local, types, offsets, connectivity, sources,
               centroid_offsets, centroid_cells, members, ncent):
    for t in range(count):
        u = tack.i64(order[t]) if ordered == 1 else t
        q = tack.i64(cut[base + u])
        c = [q % cells.cx, (q // cells.cx) % cells.cy, q // (cells.cx * cells.cy)]
        e = cells.entity_id(c)
        _emit_structured_cell(cells, c, e, batch_starts[e // batch] + local[e], kept_case,
                              kept_record, 1 if modes[e] == 1 else 0, data, whole_type, types,
                              offsets, connectivity, sources, centroid_offsets, centroid_cells,
                              members, ncent)


@tack.kernel
def _b_emit(cells, cell_list, base, starts, after, kept_case, kept_record, data, whole_type,
            types, offsets, connectivity, sources, centroid_offsets, centroid_cells, members,
            ncent):
    # Mode-2 cells' lower-end pieces, after every other cell's outputs.
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, (q // cells.cx) % cells.cy, q // (cells.cx * cells.cy)]
        e = cells.entity_id(c)
        _emit_structured_cell(cells, c, e, after[0] + starts[base + t], kept_case, kept_record,
                              0, data, whole_type, types, offsets, connectivity, sources,
                              centroid_offsets, centroid_cells, members, ncent)


@tack.kernel
def _b_emit_plane(cells, cell_list, base, starts, after, kept_case, kept_record, data,
                  whole_type, types, offsets, connectivity, sources, centroid_offsets,
                  centroid_cells, members, ncent):
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, q // cells.cx]
        e = cells.entity_id(c)
        _emit_structured_cell(cells, c, e, after[0] + starts[base + t], kept_case, kept_record,
                              0, data, whole_type, types, offsets, connectivity, sources,
                              centroid_offsets, centroid_cells, members, ncent)


@tack.func
def _row_marks2(cell_marks, modes, base, i, cx, shift):
    # A row's marks for a point, the cells that stay's and mode-2 cells' apart.
    main = 0
    b = 0
    if i < cx:
        m = cell_marks[base] >> shift
        if modes[base] == 2:
            b = m
        else:
            main = m
    if i > 0:
        m = cell_marks[base - 1] >> (shift + 4)
        if modes[base - 1] == 2:
            b = b | m
        else:
            main = main | m
    return main, b


@tack.func
def _layer_marks2(grid, cell_marks, modes, base, i, j, shift):
    main = 0
    b = 0
    if j < grid.cy:
        main, b = _row_marks2(cell_marks, modes, base, i, grid.cx, shift)
    if j > 0:
        m2, b2 = _row_marks2(cell_marks, modes, base - grid.cx, i, grid.cx, shift + 8)
        main = main | m2
        b = b | b2
    return main, b


@tack.kernel
def _slot_counts2(grid, cell_marks, modes, flags, b_flags, counts, b_counts):
    # _clip_structured._slot_counts twice: the slots the cells that stay use (the
    # main points), and those mode-2 cells use (the small dataset's points).
    for p in grid:
        g = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        base = grid.cell_start[g] + p[0] + grid.cx * (p[1] + grid.cy * k)
        mask = 0
        b_mask = 0
        if k < grid.cz:
            mask, b_mask = _layer_marks2(grid, cell_marks, modes, base, p[0], p[1], 0)
        if k > 0:
            m2, b2 = _layer_marks2(grid, cell_marks, modes, base - grid.cx * grid.cy, p[0], p[1],
                                   16)
            mask = mask | m2
            b_mask = b_mask | b2
        mask = mask & 15
        b_mask = b_mask & 15
        a = grid.point_start[g] + p[0] + grid.nx * (p[1] + grid.ny * k)
        flags[a] = tack.u8(mask)
        b_flags[a] = tack.u8(b_mask)
        counts[a] = (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + (mask >> 3)
        b_counts[a] = (b_mask & 1) + ((b_mask >> 1) & 1) + ((b_mask >> 2) & 1) + (b_mask >> 3)


@tack.func
def _box_of(box_start, p):
    # The last box whose first point is at most p.
    lo = 0
    hi = box_start.shape[0]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if box_start[mid] <= p:
            lo = mid
        else:
            hi = mid
    return lo


#: Whether the slots mode-2 cells use are numbered by sorting their keys (few such
#: cells) or by a second gather at every point (many): by their share (None), or
#: always one way (a test takes both).
_KEYED = None
_NO_KEY = tack.constant(2**62, tack.i64)


@tack.func
def _set_aside_cell(e, t, records, saved):
    saved[t] = records[e]
    records[e] = 0


@tack.kernel
def _set_aside(cells, cell_list, base, records, saved):
    # A mode-2 cell's slot marks kept apart, so clip's gather counts the others'.
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, (q // cells.cx) % cells.cy, q // (cells.cx * cells.cy)]
        _set_aside_cell(cells.entity_id(c), base + t, records, saved)


@tack.kernel
def _set_aside_plane(cells, cell_list, base, records, saved):
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, q // cells.cx]
        _set_aside_cell(cells.entity_id(c), base + t, records, saved)


@tack.func
def _cell_slot_keys(cells, c, t, marks, keys):
    # A mode-2 cell's slots as keys, point * 4 + slot, at its 32 entries; unused
    # entries ``_NO_KEY``.
    for m in range(8):
        for s in range(4):
            keys[32 * t + 4 * m + s] = _NO_KEY
    for m in range(cells.NUM_POINTS):
        nibble = (marks >> (4 * m)) & 15
        if nibble != 0:
            p = tack.i64(cells.point_id(c, _AT_POSITION[m]))
            for s in range(4):
                if (nibble >> s) & 1:
                    keys[32 * t + 4 * m + s] = p * 4 + s


@tack.kernel
def _slot_keys(cells, cell_list, base, saved, keys):
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, (q // cells.cx) % cells.cy, q // (cells.cx * cells.cy)]
        _cell_slot_keys(cells, c, base + t, saved[base + t], keys)


@tack.kernel
def _slot_keys_plane(cells, cell_list, base, saved, keys):
    for t in range(cell_list.shape[0]):
        q = tack.i64(cell_list[t])
        c = [q % cells.cx, q // cells.cx]
        _cell_slot_keys(cells, c, base + t, saved[base + t], keys)


@tack.func
def _rank(keys, n, key):
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo


@tack.kernel
def _decode_keys(entries, keys, n, ncent, first_centroid):
    # _decode_local by the sorted keys.
    for i in range(entries.shape[0]):
        e = entries[i]
        if e >= 0 or e < -ncent:
            slot = tack.i64(e) * 4 if e >= 0 else tack.i64(-e - ncent)
            entries[i] = _rank(keys, n, slot)
        else:
            entries[i] = n + (-e - 1 - first_centroid)


@tack.kernel
def _key_rows(keys, n, where, flags, starts, values, lo, hi, lo_cut, box_start, box_dims, ends,
              weights, main_of):
    # _local_slot_rows by the sorted keys: each slot's row, and its main number or -1.
    for r in range(n):
        key = keys[r]
        a = key // 4
        s = tack.i32(key % 4)
        mask = tack.i32(flags[a])
        main_of[r] = -1
        if (mask >> s) & 1:
            m = starts[a]
            for t in range(s):
                m += (mask >> t) & 1
            main_of[r] = m
        if s == 0:
            ends[r] = [a, a]
            weights[r] = 0.0
        else:
            g = _box_of(box_start, a)
            dims = box_dims[g]
            local = a - box_start[g]
            i = local % dims[0]
            j = (local // dims[0]) % dims[1]
            k = local // (dims[0] * dims[1])
            di = 1 if s == 1 else 0
            dj = 1 if s == 2 else 0
            dk = 1 if s == 3 else 0
            b = a + di + dims[0] * (dj + dims[1] * dk)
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


@tack.kernel
def _decode_local(entries, b_flags, b_starts, ncent, first_centroid, n_slots):
    # Mode-2 cells' entries to the small dataset's numbering: a slot to its rank among
    # those mode-2 cells use, a centroid's placeholder after them.
    for i in range(entries.shape[0]):
        e = entries[i]
        if e >= 0 or e < -ncent:
            slot = tack.i64(e) * 4 if e >= 0 else tack.i64(-e - ncent)
            p = slot // 4
            s = tack.i32(slot % 4)
            mask = tack.i32(b_flags[p])
            r = b_starts[p]
            for t in range(s):
                r += (mask >> t) & 1
            entries[i] = r
        else:
            entries[i] = n_slots + (-e - 1 - first_centroid)


@tack.kernel
def _local_slot_rows(grid, where, flags, starts, b_flags, b_starts, values, lo, hi, lo_cut, ends,
                     weights, main_of):
    # Each slot mode-2 cells use: its row, as _ranged_slot_points makes it, and its
    # main point's number where the cells that stay use it too, else -1.
    for p in grid:
        g = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        i = p[0]
        j = p[1]
        a = grid.point_start[g] + i + grid.nx * (j + grid.ny * k)
        b_mask = tack.i32(b_flags[a])
        if b_mask != 0:
            mask = tack.i32(flags[a])
            r = b_starts[a]
            m = starts[a]
            if b_mask & 1:
                ends[r] = [a, a]
                weights[r] = 0.0
                main_of[r] = m if mask & 1 else -1
                r += 1
            if mask & 1:
                m += 1
            for axis in range(3):
                bit = 2 << axis
                if b_mask & bit:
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
                    main_of[r] = m if mask & bit else -1
                    r += 1
                if mask & bit:
                    m += 1


@tack.kernel
def _resolve_centroids(connectivity, first_centroid):
    for i in range(connectivity.shape[0]):
        if connectivity[i] < 0:
            connectivity[i] = first_centroid - connectivity[i] - 1


def _room(b, a):
    """Room kept past ``a`` entries for a second stage of ``b``: four times, while
    that is small beside ``a``; else as many (more is copied in at the end)."""
    return 4 * b + 64 if 4 * b <= a // 4 + 64 else b


def _boxes(topology):
    """Each grid's (or box's) first point and point counts along the axes,
    ``(starts, dims)`` (a vector of three per box), from ``point_grids``."""
    grids = topology.point_grids()
    starts = grids[0][8]
    dims = np.ones((arrays.size_of(starts), 3), np.int64)
    for _, _, _, nx, ny, nz, boxes, _, _ in grids:
        dims[boxes.numpy().astype(np.int64)] = (nx, ny, nz)
    return starts, tack.array(dims, tack.vec3(tack.i64))


class _FirstPass:
    """What the first pass gives the second: its arrays (with room) and the extents
    in them of the cells that stay (``_a``) and of mode-2 cells' pieces (``_b``)."""


def _scanned_kinds(general, counts, starts, n, odt):
    """Each kind's exclusive scan of ``counts`` (vectors of the kinds) into
    ``starts``, and the kinds' totals."""
    kinds = general._KINDS
    if not n:
        return [0] * kinds
    if n <= general._SERIAL_KINDS:
        sums = tack.empty((1,), tack.vec(kinds, odt))
        general._scan_kinds(counts, starts, sums, n)
        return [int(v) for v in sums.numpy().reshape(-1)]
    totals = []
    scanned = tack.empty((n,), odt)
    for kind in range(kinds):
        general._split_counts(counts, kind, scanned)
        totals.append(exclusive_scan(scanned, scanned, n))
        general._set_kind(scanned, kind, starts)
    return totals


def _first_pass(data, groups, values, lo, hi, marks, hidden, idt, odt, precision, steps):
    structured, general = _structured(), _general()
    n = data.num_cells
    batch = general._OFFSET_BATCH
    nb = -(-n // batch)
    kinds = general._KINDS
    counts = tack.empty((n,), tack.vec(kinds, tack.u8))
    kept_case = tack.empty((n,), tack.u8)
    kept_record = tack.empty((n,), tack.i32)
    modes = tack.empty((n,), tack.u8)
    split = int(get_backend().supports_workgroups if structured._SPLIT is None
                else structured._SPLIT)
    plane = data.topology.dimension == 2
    split = 0 if plane else split
    cut = tack.empty((n if split else 1,), tack.i32)
    cut_count = tack.zeros((len(groups),), tack.i32)
    bcount = tack.zeros((len(groups),), tack.i32)
    bases = np.concatenate([[0], np.cumsum([g.count for g, _ in groups])]).astype(np.int64)
    tables = []
    for k, (group, (_, _, _, remap, _, _)) in enumerate(groups):
        table, cases, base_hi = range_tables(int(group.shape.ID))
        tables.append(table)
        if plane:
            _plane_counts1(group.view(), values, lo, hi, table, cases, base_hi, remap, counts,
                           kept_case, kept_record, modes, marks, hidden)
        else:
            _counts1(group.view(), values, lo, hi, table, cases, base_hi, remap, counts,
                     kept_case, kept_record, modes, marks, hidden, split, cut,
                     int(bases[k]) if split else 0, cut_count, k)
    cuts = cut_count.numpy() if split else None
    orders = {}
    if split and structured._BIN:
        for k, (group, _) in enumerate(groups):
            if cuts[k]:
                keys = tack.empty((int(cuts[k]),), tack.i32)
                _cut_bins(group.view(), cut, int(bases[k]), int(cuts[k]), counts, keys)
                orders[k] = argsort(keys)
                del keys
    # Mode-2 cells, each group's, listed and put in order.
    for k, (group, _) in enumerate(groups):
        _count2(group.view(), modes, bcount, k)
    per_group = [int(v) for v in bcount.numpy()]
    lists = []
    for k, (group, _) in enumerate(groups):
        if not per_group[k]:
            lists.append(None)
            continue
        listed = tack.empty((per_group[k],), tack.i32)
        fill = tack.zeros((1,), tack.i32)
        (_list2_plane if plane else _list2)(group.view(), modes, listed, fill)
        ordered = tack.empty((per_group[k],), tack.i32)
        _gathered(listed, argsort(listed), ordered)
        lists.append(ordered)
    list_bases = np.concatenate([[0], np.cumsum(per_group)]).astype(np.int64)
    listed_total = int(list_bases[-1])

    # The cells that stay: by batches, as clip_structured lays them out.
    batch_totals = tack.empty((nb,), tack.vec(kinds, tack.i32))
    local = tack.empty((n,), tack.vec(kinds, tack.u16))
    general._batch_offsets(counts, local, batch_totals, n, batch)
    del counts
    batch_starts = tack.empty((nb,), tack.vec(kinds, odt))
    totals_a = _scanned_kinds(general, batch_totals, batch_starts, nb, odt)
    del batch_totals
    # Mode-2 cells' pieces after them, in their lists' order.
    b_starts = tack.empty((max(listed_total, 1),), tack.vec(kinds, odt))
    totals_b = [0] * kinds
    if listed_total:
        b_counts = tack.empty((listed_total,), tack.vec(kinds, tack.i32))
        for k, (group, _) in enumerate(groups):
            if lists[k] is not None:
                (_b_counts_plane if plane else _b_counts)(
                    group.view(), lists[k], int(list_bases[k]), kept_case, kept_record,
                    tables[k], b_counts)
        totals_b = _scanned_kinds(general, b_counts, b_starts, listed_total, odt)
        del b_counts
    cells_a, conn_a, _, cent_a, members_a = totals_a
    cells_b, conn_b, _, cent_b, members_b = totals_b

    # A lower-clip piece can split again. Size the joined connectivity and
    # point ids for both stages, once the number of those pieces is known.
    odt = ids.at_least(odt, conn_a + general._MOST * cells_b)
    fp = _FirstPass()
    fp.cells_a, fp.conn_a, fp.cent_a, fp.members_a = cells_a, conn_a, cent_a, members_a
    fp.cells_b, fp.conn_b, fp.cent_b, fp.members_b = cells_b, conn_b, cent_b, members_b
    cap_cells = cells_a + _room(cells_b, cells_a)
    cap_conn = conn_a + _room(conn_b, conn_a)
    cap_cent = cent_a + _room(cent_b, cent_a)
    cap_members = members_a + _room(members_b, members_a)
    fp.types = tack.empty((max(cap_cells, 1),), tack.u8)
    fp.offsets = tack.zeros((cap_cells + 1,), odt)
    fp.connectivity = tack.empty((max(cap_conn, 1),), odt)
    fp.sources = tack.empty((max(cap_cells, 1),), idt)
    fp.centroid_offsets = tack.empty((cap_cent + 1,), odt)
    fp.centroid_cells = tack.empty((max(cap_cent, 1),), idt)
    fp.members = tack.empty((max(cap_members, 1),), odt)
    ncent = cent_a + cent_b
    unordered = tack.zeros((1,), tack.i32)
    after = tack.array(np.asarray([totals_a], odt.numpy_dtype), tack.vec(kinds, odt))
    out = (fp.types, fp.offsets, fp.connectivity, fp.sources, fp.centroid_offsets,
           fp.centroid_cells, fp.members)
    for k, (group, (_, _, _, _, whole_type, _)) in enumerate(groups):
        view = group.view()
        _emit1(view, kept_case, kept_record, modes, tables[k], whole_type, batch, batch_starts,
               local, *out, ncent, split)
        if split and cuts[k]:
            _cut_emit1(view, cut, int(bases[k]), int(cuts[k]), orders.get(k, unordered),
                       int(k in orders), kept_case, kept_record, modes, tables[k], whole_type,
                       batch, batch_starts, local, *out, ncent)
        if lists[k] is not None:
            (_b_emit_plane if plane else _b_emit)(
                view, lists[k], int(list_bases[k]), b_starts, after, kept_case, kept_record,
                tables[k], whole_type, *out, ncent)
    del batch_starts, local, kept_case, cut, orders, b_starts
    _close(fp.offsets, cells_a + cells_b, conn_a + conn_b)
    _close(fp.centroid_offsets, ncent, members_a + members_b)

    # Points: the main slots (the cells that stay use them), numbered; and the slots
    # mode-2 cells use, numbered apart, the small dataset's points.
    from tack.dataset.algorithms.project import _GridPoints

    num_points = data.num_points
    grids = [_GridPoints(*grid) for grid in data.topology.point_grids()]
    flags = tack.empty((max(num_points, 1),), tack.u8)
    slots = tack.empty((num_points + 1,), tack.i32)
    fp.box_start, fp.box_dims = _boxes(data.topology)
    keyed = listed_total and (_KEYED if _KEYED is not None
                              else 32 * listed_total <= num_points // 8)
    if keyed:
        # Few mode-2 cells: their marks set aside, the main points gathered as clip
        # gathers them, and the slots they use numbered by their keys (point * 4 +
        # slot), sorted.
        saved = tack.empty((listed_total,), tack.i32)
        for k, (group, _) in enumerate(groups):
            if lists[k] is not None:
                (_set_aside_plane if plane else _set_aside)(group.view(), lists[k],
                                                            int(list_bases[k]), kept_record,
                                                            saved)
        for grid in grids:
            structured._slot_counts(grid, kept_record, flags, slots)
        keys = tack.empty((32 * listed_total,), tack.i64)
        for k, (group, _) in enumerate(groups):
            if lists[k] is not None:
                (_slot_keys_plane if plane else _slot_keys)(group.view(), lists[k],
                                                            int(list_bases[k]), saved, keys)
        ordered = tack.empty((32 * listed_total,), tack.i64)
        _gathered(keys, argsort(keys), ordered)
        del keys, saved
        slot_keys, _ = unique(ordered)
        del ordered
        n_slots = arrays.size_of(slot_keys)
        if n_slots and int(slot_keys[n_slots - 1]) == _NO_KEY:
            n_slots -= 1                                # the unused entries' key
    else:
        b_flags = tack.empty((max(num_points, 1),), tack.u8)
        b_slots = tack.empty((num_points + 1,), tack.i32)
        for grid in grids:
            _slot_counts2(grid, kept_record, modes, flags, b_flags, slots, b_slots)
    del kept_record, lists
    starts = slots if odt == tack.i32 else tack.empty((num_points + 1,), odt)
    main = int(exclusive_scan(slots, starts, num_points, close=True))
    del slots
    if not keyed:
        b_starts = b_slots if odt == tack.i32 else tack.empty((num_points + 1,), odt)
        n_slots = (int(exclusive_scan(b_slots, b_starts, num_points, close=True))
                   if listed_total else 0)
        del b_slots
    if conn_a:
        structured._decode(fp.connectivity[0:conn_a], flags, starts, ncent)
    if members_a:
        structured._decode(fp.members[0:members_a], flags, starts, ncent)
    for begin, count, array in ((conn_a, conn_b, fp.connectivity),
                                (members_a, members_b, fp.members)):
        if count and keyed:
            _decode_keys(array[begin:begin + count], slot_keys, n_slots, ncent, cent_a)
        elif count:
            _decode_local(array[begin:begin + count], b_flags, b_starts, ncent, cent_a, n_slots)
    fp.main, fp.n_slots = main, n_slots
    cap_rows = main + _room(conn_b + cent_b, main)
    fp.ends = tack.empty((max(cap_rows, 1),), tack.vec(2, idt))
    fp.weights = tack.empty((max(cap_rows, 1),), precision)
    # Which end a slot's crossing is at is decided against lo in the values'
    # precision, as the cell pass decided its cells' modes (`_ranged_slot_points`).
    lo_cut = float(np.asarray(lo, precision.numpy_dtype))
    if main:
        for grid in grids:
            _ranged_slot_points(grid, steps, flags, starts, values, lo, hi, lo_cut, fp.ends,
                                fp.weights)
    fp.local_ends = tack.empty((max(n_slots, 1),), tack.vec(2, idt))
    fp.local_weights = tack.empty((max(n_slots, 1),), precision)
    fp.main_of = tack.empty((max(n_slots, 1),), odt)
    if n_slots and keyed:
        _key_rows(slot_keys, n_slots, steps, flags, starts, values, lo, hi, lo_cut, fp.box_start,
                  fp.box_dims, fp.local_ends, fp.local_weights, fp.main_of)
    elif n_slots:
        for grid in grids:
            _local_slot_rows(grid, steps, flags, starts, b_flags, b_starts, values, lo, hi, lo_cut,
                             fp.local_ends, fp.local_weights, fp.main_of)
    if not keyed:
        del b_flags, b_starts
    fp.flags, fp.starts = flags, starts
    return fp


# ── The second stage ────────────────────────────────────────────────

@tack.kernel
def _shifted(values, by, out):
    for i in range(out.shape[0]):
        out[i] = values[i] - by


@tack.kernel
def _copied(values, out):
    # ``values`` into the start of ``out``, which may be longer.
    for i in range(values.shape[0]):
        out[i] = values[i]


@tack.kernel
def _stage_points(ends2, main_of, n_rows, local_ends, flags, starts, box_start, box_dims,
                  target, kind, fresh):
    # Each second-stage point: a main point (``target``, ``kind`` -1), or new, by a
    # row between two grid points (0), a B-only point's row (1), or placed by the
    # final carry with the two clips' values (2).
    for r in range(target.shape[0]):
        ab = ends2[r]
        t = -1
        how = 2
        if ab[0] == ab[1]:
            if ab[0] < n_rows:
                t = main_of[ab[0]]
                how = -1 if t >= 0 else 1
        elif ab[0] < n_rows and ab[1] < n_rows:
            # Between two grid points (a B-only one too: a mode-1 cell may drop a point
            # and still cut its edge) along an axis: maybe a main slot.
            ea = local_ends[ab[0]]
            eb = local_ends[ab[1]]
            if ea[0] == ea[1] and eb[0] == eb[1]:
                how = 0
                p = min(ea[0], eb[0])
                d = max(ea[0], eb[0]) - p
                g = _box_of(box_start, p)
                dims = box_dims[g]
                local = p - box_start[g]
                i = local % dims[0]
                j = (local // dims[0]) % dims[1]
                k = local // (dims[0] * dims[1])
                axis = -1
                if d == 1 and i < dims[0] - 1:
                    axis = 0
                elif d == dims[0] and j < dims[1] - 1:
                    axis = 1
                elif d == dims[0] * dims[1] and k < dims[2] - 1:
                    axis = 2
                if axis >= 0:
                    mask = tack.i32(flags[p])
                    if (mask >> (axis + 1)) & 1:
                        t = starts[p]
                        for u in range(axis + 1):
                            t += (mask >> u) & 1
                        how = -1
        target[r] = t
        kind[r] = how
        fresh[r] = 1 if how >= 0 else 0


@tack.kernel
def _new_rows(kind, fresh_index, ends2, weights2, local_ends, local_weights, n_rows, main,
              ends, weights):
    for r in range(kind.shape[0]):
        how = kind[r]
        if how >= 0:
            at = main + fresh_index[r]
            ab = ends2[r]
            if how == 0:
                ends[at] = [local_ends[ab[0]][0], local_ends[ab[1]][0]]
                weights[at] = weights2[r]
            elif how == 1:
                ends[at] = local_ends[ab[0]]
                weights[at] = local_weights[ab[0]]
            else:
                # Its values are placed (_Placed); a row there for the point marks, its
                # first end's where that is a row.
                if ab[0] < n_rows:
                    ends[at] = local_ends[ab[0]]
                else:
                    ends[at] = local_ends[0]
                weights[at] = 0.0


@tack.kernel
def _joined_ids(target, fresh_index, main, count2, first_centroid, out):
    # The second stage's numbering (its points, then its centroids) to the output's.
    for r in range(out.shape[0]):
        if r < count2:
            out[r] = target[r] if target[r] >= 0 else main + fresh_index[r]
        else:
            out[r] = first_centroid + (r - count2)


@tack.kernel
def _is_placed(kind, flags):
    for r in range(kind.shape[0]):
        flags[r] = 1 if kind[r] == 2 else 0


@tack.kernel
def _placed_list(kind, fresh_index, main, slots, rows, at):
    for r in range(kind.shape[0]):
        if kind[r] == 2:
            rows[slots[r]] = r
            at[slots[r]] = main + fresh_index[r]


@tack.kernel
def _put_cells(types2, offsets2, connectivity2, sources2, piece_sources, cell_base, conn_base,
               table, types, offsets, connectivity, sources):
    # The second stage's cells after those that stay, their points the output's.
    for i in range(types2.shape[0]):
        types[cell_base + i] = types2[i]
        offsets[cell_base + i] = conn_base + offsets2[i]
        sources[cell_base + i] = piece_sources[sources2[i]]
        for k in range(offsets2[i + 1] - offsets2[i]):
            connectivity[conn_base + offsets2[i] + k] = table[connectivity2[offsets2[i] + k]]


@tack.kernel
def _put_centroids(offsets2, cells2, piece_sources, cent_base, member_base, offsets, cells):
    for c in range(cells2.shape[0]):
        offsets[cent_base + c] = member_base + offsets2[c]
        cells[cent_base + c] = piece_sources[cells2[c]]


@tack.kernel
def _put_members(members2, member_base, table, members):
    for i in range(members2.shape[0]):
        members[member_base + i] = table[members2[i]]


@tack.kernel
def _scatter_rows(values, rows, at, out):
    for i in range(rows.shape[0]):
        out[at[i]] = values[rows[i]]


class _Placed:
    """``Interpolate.exact`` for the second stage's points that are no row of the
    input's: their values as the two clips carry them (``staged``, the second
    stage's carried output, its row ``rows[i]`` at output point ``at[i]``)."""

    def __init__(self, data, staged, rows, at):
        self.rows, self.at = rows, at
        self.values = {data.geometry: staged.geometry.values}
        for key, field in data.fields.items():
            if key in staged.fields:
                carried = staged.fields[key]
                self.values[field] = carried.values
                if field.gradient is not None and carried.gradient is not None:
                    self.values[field.gradient] = carried.gradient.values

    def __call__(self, field, values):
        if field in self.values:
            _scatter_rows(self.values[field], self.rows, self.at, values)


def _grown(array, size, keep):
    """``array`` with room for ``size`` entries, its first ``keep`` kept: itself
    where it has the room, else a larger copy."""
    if arrays.size_of(array) >= size:
        return array
    out = tack.empty((max(size, 1),), array.dtype)
    if keep:
        _copied(array[0:keep], out)
    return out


def _second_stage(data, fp, name, upper, precision, with_range, kept):
    """The upper clip of mode-2 cells' pieces and the output joined from them and
    the cells that stay (the module's docstring)."""
    general = _general()
    odt = fp.connectivity.dtype
    idt = data.id_dtype
    ca, cb, ka, kb = fp.cells_a, fp.cells_b, fp.conn_a, fp.conn_b
    na, nbc, ma, mb = fp.cent_a, fp.cent_b, fp.members_a, fp.members_b
    main, n_rows = fp.main, fp.n_slots

    # The small dataset: the pieces over the slots mode-2 cells use and their
    # centroids (the first pass numbered them so), carried from the input.
    local_conn = tack.empty((max(kb, 1),), odt)
    _copied(fp.connectivity[ka:ka + kb], local_conn)
    local_offsets = tack.empty((cb + 1,), odt)
    _shifted(fp.offsets[ca:ca + cb + 1], ka, local_offsets)
    local_types = tack.empty((cb,), tack.u8)
    _copied(fp.types[ca:ca + cb], local_types)
    piece_sources = tack.empty((cb,), idt)
    _copied(fp.sources[ca:ca + cb], piece_sources)
    pieces = UnstructuredTopology(local_types, local_offsets, local_conn[0:kb],
                                  num_points=n_rows + nbc)
    local_ends, local_weights = fp.local_ends, fp.local_weights
    local_avg = local_avg_cells = None
    if nbc:
        avg_offsets = tack.empty((nbc + 1,), odt)
        _shifted(fp.centroid_offsets[na:na + nbc + 1], ma, avg_offsets)
        avg_members = tack.empty((max(mb, 1),), odt)
        _copied(fp.members[ma:ma + mb], avg_members)
        local_avg = (avg_offsets, avg_members[0:mb])
        local_avg_cells = tack.empty((nbc,), idt)
        _copied(fp.centroid_cells[na:na + nbc], local_avg_cells)
    rows = Interpolate(local_ends[0:n_rows] if n_rows else tack.empty((0,), local_ends.dtype),
                       local_weights[0:n_rows] if n_rows else tack.empty((0,), precision),
                       averages=local_avg, average_cells=local_avg_cells)
    part = carry(data, pieces, points=rows, cells=Pieces(piece_sources), fields=with_range)
    groups2 = [(g, general._shape_tables(int(g.shape.ID), True)) for g in pieces.groups()
               if g.count]
    values2 = arrays._computed(_converted(_point_values(part.fields[name].values,
                                                       part.num_points), precision))
    marks2, hidden2 = _masks(part)
    out2, points2, sources2 = general._clip_parts(
        part, groups2, values2, float(upper), 1, marks2, hidden2, pieces.id_dtype,
        ids.for_output(part, general._MOST * cb), precision)

    # The second stage's points: main points, or new rows after the main ones.
    count2 = arrays.size_of(points2.weights)
    n_avg2 = 0 if points2.averages is None else arrays.size_of(points2.averages[0]) - 1
    target = tack.empty((max(count2, 1),), odt)
    kind = tack.empty((max(count2, 1),), tack.i32)
    fresh = tack.empty((max(count2, 1),), odt)
    if count2:
        _stage_points(points2.ends, fp.main_of, n_rows, local_ends, fp.flags, fp.starts,
                      fp.box_start, fp.box_dims, target, kind, fresh)
    fresh_index = tack.empty((count2 + 1,), odt)
    k_new = int(exclusive_scan(fresh, fresh_index, count2, close=True)) if count2 else 0
    del fresh
    rows_total = main + k_new
    ends = _grown(fp.ends, rows_total, main)
    weights = _grown(fp.weights, rows_total, main)
    if k_new:
        _new_rows(kind, fresh_index, points2.ends, points2.weights, local_ends, local_weights,
                  n_rows, main, ends, weights)
    first_centroid = rows_total + na
    table = tack.empty((count2 + n_avg2 + 1,), odt)
    _joined_ids(target, fresh_index, main, count2, first_centroid, table)

    # The cells: those that stay, then the second stage's.
    n2, c2 = out2.num_cells, arrays.size_of(out2.connectivity)
    types = _grown(fp.types, ca + n2, ca)
    offsets = _grown(fp.offsets, ca + n2 + 1, ca + 1)
    connectivity = _grown(fp.connectivity, ka + c2, ka)
    sources = _grown(fp.sources, ca + n2, ca)
    if ka:
        _resolve_centroids(connectivity[0:ka], rows_total)
    if n2:
        _put_cells(out2.types, out2.offsets, out2.connectivity, sources2, piece_sources, ca, ka,
                   table, types, offsets, connectivity, sources)
    _close(offsets, ca + n2, ka + c2)
    # The centroids: those of the cells that stay, then the second stage's.
    m2 = arrays.size_of(points2.averages[1]) if n_avg2 else 0
    centroid_offsets = _grown(fp.centroid_offsets, na + n_avg2 + 1, na + 1)
    centroid_cells = _grown(fp.centroid_cells, na + n_avg2, na)
    members = _grown(fp.members, ma + m2, ma)
    if n_avg2:
        _put_centroids(points2.averages[0], points2.average_cells, piece_sources, na, ma,
                       centroid_offsets, centroid_cells)
        if m2:
            _put_members(points2.averages[1], ma, table, members)
    _close(centroid_offsets, na + n_avg2, ma + m2)

    # Values the input's rows cannot give: carried as the two clips carry them.
    placed = None
    flags = tack.empty((max(count2, 1),), odt)
    if count2:
        _is_placed(kind, flags)
    slots = tack.empty((count2 + 1,), odt)
    n_placed = int(exclusive_scan(flags, slots, count2, close=True)) if count2 else 0
    if n_placed:
        rows_of = tack.empty((n_placed,), odt)
        at = tack.empty((n_placed,), odt)
        _placed_list(kind, fresh_index, main, slots, rows_of, at)
        remaining = None if kept is None else [k for k in kept if k in part.fields]
        staged = carry(part, out2, points=points2, cells=Pieces(sources2), fields=remaining)
        placed = _Placed(data, staged, rows_of, at)
    averaged = na + n_avg2
    joined = Interpolate(ends[0:rows_total] if rows_total else tack.empty((0,), ends.dtype),
                         weights[0:rows_total] if rows_total else tack.empty((0,), precision),
                         averages=((centroid_offsets[0:averaged + 1], members[0:ma + m2])
                                   if averaged else None),
                         average_cells=centroid_cells[0:averaged] if averaged else None,
                         exact=placed)
    topology = UnstructuredTopology(types[0:ca + n2], offsets[0:ca + n2 + 1],
                                    connectivity[0:ka + c2] if ka + c2
                                    else tack.empty((0,), odt),
                                    num_points=rows_total + averaged)
    return carry(data, topology, points=joined, cells=Pieces(sources[0:ca + n2]), fields=kept)


def _only_first(data, fp, precision, kept):
    """The output where no cell is cut again: the first pass's, as it is."""
    ca, ka, na, ma, main = fp.cells_a, fp.conn_a, fp.cent_a, fp.members_a, fp.main
    if ka:
        _resolve_centroids(fp.connectivity[0:ka], main)
    topology = UnstructuredTopology(fp.types[0:ca], fp.offsets[0:ca + 1],
                                    fp.connectivity[0:ka] if ka
                                    else tack.empty((0,), fp.connectivity.dtype),
                                    num_points=main + na)
    points = Interpolate(fp.ends[0:main] if main else tack.empty((0,), fp.ends.dtype),
                         fp.weights[0:main] if main else tack.empty((0,), precision),
                         averages=(fp.centroid_offsets[0:na + 1], fp.members[0:ma])
                         if na else None,
                         average_cells=fp.centroid_cells[0:na] if na else None)
    return carry(data, topology, points=points, cells=Pieces(fp.sources[0:ca]), fields=kept)


def isovolume_structured(data, name, lower, upper, with_range, kept):
    """``isovolume``'s two clips of ``data`` at ``lower`` and below ``upper`` (by its
    field ``name``) in one pass, carrying ``kept`` (the second stage's small dataset
    carries ``with_range``); None where the structured path does not apply (cells
    that are not hexahedra or quads numbered along the axes, a field or geometry
    off the points, ids too wide), for the two clips."""
    general = _general()
    field = data.fields[name]
    if not isinstance(data.geometry.space, H1) or not (
            isinstance(field.space, H1) or (isinstance(field.space, Values)
                                            and field.space.on == "points")):
        return None
    n = data.num_cells
    if not general._STRUCTURED or not n:
        return None
    # Ownership of a second-stage crossing depends on its first-stage
    # endpoints (sometimes centroids), and on which ghost cells survived
    # the first clip. The two full carries preserve that information.
    if data.ghosts is not None:
        from tack.dataset.ghosts import Ghosts, _has

        if (_has(data.ghosts.points, Ghosts.DUPLICATEPOINT)
                or _has(data.ghosts.cells, Ghosts.DUPLICATECELL)):
            return None
    groups = []
    for group in data.topology.groups():
        if group.count:
            t = general._shape_tables(int(group.shape.ID), False)
            if t is None:
                return None
            groups.append((group, t))
    idt = data.id_dtype
    odt = ids.for_output(data, general._MOST * n)
    if not (n <= ids.LIMIT and (odt == tack.i64
                                or 4 * (data.num_points + 1) + n <= ids.LIMIT)):
        return None
    steps = steps_of(data, groups)
    if steps is None:
        return None
    precision = _floating_dtype(field.values)
    # Stored, as clip stores them: the kernels keep a cell's corners in a local
    # array like the values, and a box set's table of its boxes' arrays (#663)
    # is a device class, which tack.local_array_like refuses.
    values = arrays._computed(_converted(_point_values(field.values, data.num_points),
                                         precision))
    marks, hidden = _masks(data)
    fp = _first_pass(data, groups, values, float(lower), float(upper), marks, hidden, idt, odt,
                     precision, steps)
    if not fp.cells_b:
        return _only_first(data, fp, precision, kept)
    return _second_stage(data, fp, name, upper, precision, with_range, kept)
