# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Ghost cells of an AMR hierarchy, and fine data averaged down onto coarse.

Every value a box holds but does not own is a weighted sum of values other
boxes own: a ghost cell or point a sibling box holds is that box's value
(weight 1, AMReX's ``FillBoundary``); one no sibling holds takes the coarser
level's -- the coarse cell's value for a cell (injection), the coarse cell's
corners by linear weights for a point (``FillPatchTwoLevels``). So each is a
``_Fill``: a ``tack.communication.Plan`` that brings the sources' values next
to each destination box, over devices and MPI ranks, and one kernel that sums
them by weight. A grid's positions are filled the same way, so rectilinear and
curvilinear boxes get their ghost layers' geometry from their siblings, or
interpolated in the coarse cells.

A coarse cell a finer level covers takes its fine cells' average
(``average_down``), found from the boxes alone: a kernel over the coarse cells
each pair of a coarse box and a finer box over it covers, summing the fine
values where they are and writing the coarse value at once; only the fine
values another device or rank holds are staged and sent (`_average_level`).
"""

import functools
import math

import numpy as np

import tack
from tack import arrays
from tack import communication as tc
from tack.algorithms import exclusive_scan
from tack.arrays import CartesianProduct, UniformCoordinates
from tack.dataset import _box_pairs, _matching, ids
from tack.dataset.amr import AMRDataSet, _box_device, _mark
from tack.dataset.carry import _point_values
from tack.dataset.dataset import DataSet, Field, _split_key
from tack.dataset.ghosts import Ghosts
from tack.dataset.partitioned import agree, common_origin, field_units
from tack.dataset.spaces import H1, Constant, Values
from tack.dataset.topology import StructuredTopology
from tack.runtime.dispatch import backend_of

__all__ = ["average_down"]


@tack.kernel
def _apply(staged, offsets, entries, weights, targets, values):
    # Each target's value: its sources' staged values, summed by weight.
    for j in range(targets.shape[0]):
        first = offsets[j]
        total = staged[entries[first]] * weights[first]
        for e in range(first + 1, offsets[j + 1]):
            total += staged[entries[e]] * weights[e]
        values[targets[j]] = total


@tack.kernel
def _pick(staged, picks, targets, values):
    # An integer value: its weightiest source's, unchanged.
    for j in range(targets.shape[0]):
        values[targets[j]] = staged[picks[j]]


@tack.kernel
def _divide(sums, measures, targets, values):
    for j in range(targets.shape[0]):
        values[targets[j]] = sums[targets[j]] / measures[targets[j]]


class _Fill:
    """Values of some entries of each box as weighted sums of other boxes' entries,
    one group at a time (``_Groups``: a rank's boxes on one device, their arrays
    end to end): a ``Plan`` between groups stages the sources other groups hold
    after the group's own values, and one kernel sums each target's sources by
    weight. Rows of one box per block, and a plan with a pair for every two boxes
    that touch, made AMR-Wind's 3,328 boxes 326,480 launches a fill."""

    def __init__(self, groups, kind, parts):
        """``parts[g]``, for each of this rank's groups: its ``_Part``, on its device.
        The rows stay there; only the sources other groups hold come to the host,
        to make the plan that stages them (none where a rank has one device)."""
        self.groups, self.kind = groups, kind
        blocks = groups.blocks
        self.boxes, receives = {}, {}
        for g in blocks.local:
            part = parts[g]
            n = groups.size(g, kind)
            count = int(part.groups.shape[0])
            idt = part.places.dtype            # i32 where every place fits (`_ghost_parts`)
            with blocks.device(g):
                entries = tack.empty((count,), idt)
                remote = tack.empty((count,), idt)
                if count:
                    _local_entries(part.groups, part.places, g, entries, remote)
                held = exclusive_scan(remote, remote, count)
                keys = np.zeros((0, 2), np.int64)
                if held:
                    at = tack.empty((held,), tack.i64)
                    pairs = tack.empty((held, 2), tack.i64)
                    _remote_sources(part.groups, part.places, g, remote, at, pairs)
                    # Each (group, place) as one i64: NumPy's unique of rows sorts
                    # them as opaque values, 12 s for the 11.6M points one rank of
                    # two stages from the other on AMR-Wind, where this is 0.55.
                    pairs = pairs.numpy()
                    stride = int(pairs[:, 1].max()) + 1
                    packed, slot = np.unique(pairs[:, 0] * stride + pairs[:, 1],
                                             return_inverse=True)
                    keys = np.stack([packed // stride, packed % stride], axis=1)
                    _put(at, tack.array(n + slot.reshape(-1).astype(np.int64), tack.i64),
                         entries)
                picks = tack.empty((part.rows,), idt)
                if part.rows:
                    _heaviest(part.offsets, part.numerators, entries, picks)
            receives[g] = {int(source): (keys[keys[:, 0] == source, 1],
                                         n + np.flatnonzero(keys[:, 0] == source))
                           for source in np.unique(keys[:, 0])}
            self.boxes[g] = {"n": n, "m": len(keys), "rows": part.rows, "den": part.den,
                             "numerators": part.numerators,
                             "device": {"targets": part.targets, "offsets": part.offsets,
                                        "entries": entries, "picks": picks}}
        self.plan = _matching.plan(blocks, receives)

    def run(self, values, combine=True):
        """Fill the targets of ``values`` (this rank's boxes' arrays of one kind, in
        the order the hierarchy holds them), in place. With ``combine`` false,
        integer arrays included, each target takes its weightiest source's
        value."""
        groups, blocks = self.groups, self.groups.blocks
        combined, in_place = {}, set()
        for g in blocks.local:
            box = self.boxes[g]
            parts = [values[i] for i in groups.members[g]]
            with blocks.device(g):
                # The group's values where they are one stretch of memory with room
                # made for the staged sources after them (`ghost_cells`' grown arrays,
                # `_GroupArrays`; with no staged sources, `in_device_buffers`' too):
                # filled where they are, nothing copied in or back.
                joined = arrays._joined_view(parts, box["m"]) if parts else None
                if joined is not None:
                    combined[g] = joined
                    in_place.add(g)
                    continue
                if box["m"] or not parts:
                    # A device none of whose boxes take part still joins the exchange.
                    dtype = values[0].dtype if values else tack.f32
                    parts = [*parts, tack.zeros((box["m"],), dtype)]
                combined[g] = tack.concat(parts) if len(parts) > 1 else parts[0].copy()
        self.plan.run(combined)
        self.fill_groups(combined, combine)
        for g in blocks.local:
            if g in in_place or not self.boxes[g]["rows"]:
                continue
            with blocks.device(g):
                for i, start in zip(groups.members[g], groups.starts(g, self.kind)):
                    _copy_into(combined[g], int(start), values[i])

    def fill_groups(self, combined, combine=True):
        """The fill's kernel on each group's buffer (``combined[g]``: the group's
        values, then its staged sources, exchanged already); ``combine`` as `run`'s."""
        blocks = self.groups.blocks
        for g in blocks.local:
            box, buffer = self.boxes[g], combined[g]
            if not box["rows"]:
                continue
            with blocks.device(g):
                scalar = getattr(buffer.dtype, "scalar_dtype", buffer.dtype)
                tables = self._tables(g, scalar)
                if combine and scalar.numpy_dtype.kind == "f":
                    _apply(buffer, tables["offsets"], tables["entries"], tables["weights"],
                           tables["targets"], buffer)
                else:
                    _pick(buffer, tables["picks"], tables["targets"], buffer)

    def _tables(self, g, scalar):
        """Group ``g``'s rows on its device; the weights per floating type, made at
        its first run (``update_ghosts`` runs a fill again and again)."""
        box = self.boxes[g]
        tables = box["device"]
        key = ("weights", scalar)
        if key not in tables:
            weights = tack.empty((box["numerators"].shape[0],), scalar)
            if weights.shape[0]:
                _weights_of(box["numerators"], tack.full((1,), box["den"], scalar), weights)
            tables[key] = weights
        return {**tables, "weights": tables[key]}


@tack.kernel
def _local_entries(groups, places, g, entries, remote):
    # A source the group holds is its place; another group's is staged (remote).
    for e in range(groups.shape[0]):
        entries[e] = places[e]
        remote[e] = 1 if groups[e] != g else 0


@tack.kernel
def _remote_sources(groups, places, g, positions, at, pairs):
    # positions: the remote flags scanned. Each remote source's entry and (group,
    # place), in entry order.
    for e in range(groups.shape[0]):
        if groups[e] != g:
            k = positions[e]
            at[k] = e
            pairs[k, 0] = groups[e]
            pairs[k, 1] = places[e]


@tack.kernel
def _put(at, values, out):
    for k in range(at.shape[0]):
        out[at[k]] = values[k]


@tack.kernel
def _heaviest(offsets, numerators, entries, picks):
    # Each row's first source of the largest weight: an integer takes its value.
    for j in range(picks.shape[0]):
        best = offsets[j]
        for e in range(offsets[j] + 1, offsets[j + 1]):
            if numerators[e] > numerators[best]:
                best = e
        picks[j] = entries[best]


@tack.kernel
def _weights_of(numerators, den, weights):
    # A weight in the values' type: the integer numerator over the denominator,
    # one division, so the same rational rounds alike in every type.
    for e in range(weights.shape[0]):
        weights[e] = numerators[e] / den[0]


@tack.kernel
def _copy_into(source, start, values):
    for i in range(values.shape[0]):
        values[i] = source[start + i]


# -- where boxes are ------------------------------------------------------------------

class _Groups:
    """This rank's boxes by device: each device's boxes a group, a block of
    ``tack.communication``, its boxes' arrays end to end in hierarchy order; and,
    gathered over ranks, every box's group and the start of its arrays (of
    ``extents``, cells and points) in its group's."""

    def __init__(self, amr, extents, levels=None):
        """``levels``: the levels whose boxes are members (all by default); the groups
        are the devices of every box, so every rank makes the same blocks."""
        d = amr.dimension
        # In bulk: each box's device from its marks (`_box_device`; ``DataSet.device``
        # searches every part), sizes by level in NumPy, members by index arrays.
        # Box by box this was 0.12 s of AMR-Wind's 15,598 boxes.
        devices, of_box, levels_of, ks, lengths = [], [], [], [], {"cells": [], "points": []}
        self.local, self.pieces, self.devices = [], [], []
        for level, pieces in enumerate(amr.levels):
            if levels is not None and level not in levels:
                for box in pieces:          # every box's device makes the groups
                    device = _box_device(box)
                    if device not in devices:
                        devices.append(device)
                continue
            first = amr._first[level]
            for k, box in enumerate(pieces):
                device = _box_device(box)
                if device not in devices:
                    devices.append(device)
                self.local.append((level, first + k))
                self.pieces.append(box)
                self.devices.append(device)
                of_box.append(devices.index(device) if len(devices) > 1 else 0)
            ext = extents[level][first:first + len(pieces)]
            span = ext[:, 1, :d] - ext[:, 0, :d]
            lengths["cells"].append(np.prod(span, axis=1))
            lengths["points"].append(np.prod(span + 1, axis=1))
            levels_of.append(np.full(len(pieces), level, np.int64))
        self.blocks = tc.Blocks(devices, amr.world)
        gids = np.asarray(list(self.blocks.local), np.int64)
        of_box = np.asarray(of_box, np.int64)
        self._level = np.concatenate(levels_of) if levels_of else np.zeros(0, np.int64)
        self.members = {int(g): np.flatnonzero(of_box == n).tolist()
                        for n, g in enumerate(gids)}
        self._sizes = {kind: (np.concatenate(v).astype(np.int64) if v else
                              np.zeros(0, np.int64)) for kind, v in lengths.items()}
        base = {kind: np.zeros(len(self.local), np.int64) for kind in lengths}
        for g, members in self.members.items():
            for kind in lengths:
                counts = self._sizes[kind][members]
                base[kind][members] = np.concatenate([[0], np.cumsum(counts)[:-1]])
        # Per level, over every rank's boxes in the hierarchy's order: group and starts.
        group_of = gids[of_box] if len(of_box) else np.zeros(0, np.int64)
        self.group, self.cell_base, self.point_base = [], [], []
        for level in range(amr.num_levels):
            mine = np.flatnonzero(self._level == level)
            row = np.stack([group_of[mine], base["cells"][mine], base["points"][mine]], axis=1)
            every = np.concatenate(amr.world._allgather(row)).reshape(-1, 3)
            self.group.append(every[:, 0])
            self.cell_base.append(every[:, 1])
            self.point_base.append(every[:, 2])

    def size(self, g, kind):
        return int(self._sizes[kind][self.members[g]].sum())

    def starts(self, g, kind):
        lengths = self._sizes[kind][self.members[g]]
        return np.concatenate([[0], np.cumsum(lengths)[:-1]])

    def boxes(self, g, level):
        """The group's boxes of ``level``: their places in the hierarchy's order of this
        rank's boxes, and their global indices in the level."""
        members = np.asarray(self.members[g], np.int64)
        places = members[self._level[members] == level].tolist()
        return places, np.asarray([self.local[i][1] for i in places], np.int64)


@tack.device_class
class _LevelBoxes:
    """A level's boxes on a device, a view of the hierarchy's ``BoxTable`` (its
    boxes, bins and searches, ``_box_table``), with each box's arrays' extent and its
    place in its group's: what the source kernels look up. Boxes are the level's
    own ids (``table``'s less ``base``)."""

    def __init__(self, amr, groups, extents, level, device):
        from tack.dataset._box_table import box_table

        table = box_table(amr, device)
        ext = extents[level]
        base = int(table.starts[level])
        n = int(table.starts[level + 1]) - base

        def put(a):
            return tack.array(np.ascontiguousarray(a, np.int64).reshape(-1), tack.i64)

        self.table = table
        self.level = int(level)
        self.base = base
        # A box past every box of the level: no box is below it.
        self.big = int(table.count) + 1
        self.lo = arrays.View(table.lo, 3 * base, max(3 * n, 1))
        self.hi = arrays.View(table.hi, 3 * base, max(3 * n, 1))
        with device:
            self.elo, self.ehi = put(ext[:, 0]), put(ext[:, 1])
            self.group = put(groups.group[level])
            self.cbase, self.pbase = put(groups.cell_base[level]), put(groups.point_base[level])
        self.d = int(amr.dimension)

    @tack.func
    def holds(self, j, q0, q1, q2, closed):
        """Whether box ``j`` holds index ``q``: ``[lo, hi)``, or ``[lo, hi]`` closed."""
        return self.table.holds(self.base + j, q0, q1, q2, closed)

    @tack.func
    def find(self, q0, q1, q2, closed, skip, below):
        """The lowest box below ``below``, other than ``skip``, that holds ``q``, or -1."""
        other = self.base + skip if skip >= 0 else skip
        found = self.table.find(self.level, q0, q1, q2, closed, other, self.base + below)
        return found - self.base if found >= 0 else found

    @tack.func
    def row_boxes(self, q1, q2, x0, x1, closed, skip, most, found):
        """The boxes other than ``skip`` that hold ``(q1, q2)`` along y and z
        (``[lo, hi)``, or ``[lo, hi]`` closed) and meet ``[x0, x1]`` along x, in
        ``found`` in increasing order: their number, or -1 where there are more than
        ``most`` (at most ``found``'s size)."""
        other = self.base + skip if skip >= 0 else skip
        count = self.table.row_boxes(self.level, q1, q2, x0, x1, closed, other, most, found)
        for m in range(count):
            found[m] = found[m] - self.base
        return count

    @tack.func
    def pick(self, found, count, q0, closed):
        """The first of ``found`` (``count`` of them, `row_boxes`') whose x extent
        holds ``q0``, or -1."""
        s = -1 + 0 * q0
        m = 0 * q0
        while m < count and s < 0:
            j = found[m]
            if q0 >= self.lo[3 * j] and (q0 < self.hi[3 * j]
                                         or (closed == 1 and q0 == self.hi[3 * j])):
                s = j
            m += 1
        return s

    @tack.func
    def find_scaled(self, q0, q1, q2, r0, r1, r2):
        """The lowest box that holds ``q / r`` (a finer level's point), closed, or -1."""
        found = self.table.find_scaled(self.level, q0, q1, q2, r0, r1, r2)
        return found - self.base if found >= 0 else found

    @tack.func
    def at(self, j, q0, q1, q2, points):
        """Where index ``q`` is in box ``j``'s own arrays: its place in the box's extent,
        x fastest (points one more a side)."""
        extra = 1 if points == 1 else 0
        nx = self.ehi[3 * j] - self.elo[3 * j] + extra
        ny = self.ehi[3 * j + 1] - self.elo[3 * j + 1] + extra
        flat = q2 - self.elo[3 * j + 2] if self.d > 2 else q2 - q2
        if self.d > 1:
            flat = flat * ny + (q1 - self.elo[3 * j + 1])
        return flat * nx + (q0 - self.elo[3 * j])

    @tack.func
    def place(self, j, q0, q1, q2, points):
        """Where index ``q`` of box ``j``'s arrays is in its group's: its start plus the
        index's place in the box's extent (`at`)."""
        start = self.pbase[j] if points == 1 else self.cbase[j]
        return start + self.at(j, q0, q1, q2, points)


@tack.func
def _entry(offsets, n, e):
    """The box (an index into ``offsets``) whose entries hold entry ``e``."""
    low = 0
    high = n
    while high - low > 1:
        mid = (low + high) // 2
        if offsets[mid] <= e:
            low = mid
        else:
            high = mid
    return low


@tack.func
def _index(same, j, r, points, use_box):
    """Entry ``r`` of box ``j``'s extent (or of the box itself), x fastest: ``(q0, q1,
    q2)``."""
    extra = 1 if points == 1 else 0
    lo0 = same.lo[3 * j] if use_box == 1 else same.elo[3 * j]
    lo1 = same.lo[3 * j + 1] if use_box == 1 else same.elo[3 * j + 1]
    lo2 = same.lo[3 * j + 2] if use_box == 1 else same.elo[3 * j + 2]
    hi0 = same.hi[3 * j] if use_box == 1 else same.ehi[3 * j]
    hi1 = same.hi[3 * j + 1] if use_box == 1 else same.ehi[3 * j + 1]
    nx = hi0 - lo0 + extra
    ny = (hi1 - lo1 + extra) if same.d > 1 else hi1 - hi1 + 1
    q0 = lo0 + r % nx
    q1 = lo1 + (r // nx) % ny if same.d > 1 else lo1
    q2 = lo2 + r // (nx * ny) if same.d > 2 else lo2
    return q0, q1, q2


@tack.func
def _hole(same, j, a, points):
    """Axis ``a`` of box ``j``'s grown extent, for ``_row_of``: its size, and the
    start and size of the hole in it, the entries a sibling never holds (the box's
    own cells, or its own points off its boundary); an axis the boxes lack is one
    entry, inside the hole."""
    n = 1 + 0 * j
    start = 0 * j
    size = 1 + 0 * j
    if a < same.d:
        lo = same.lo[3 * j + a]
        hi = same.hi[3 * j + a]
        elo = same.elo[3 * j + a]
        n = same.ehi[3 * j + a] - elo + points
        start = lo - elo + points
        size = hi - lo - points
    return n, start, size


def _shell_sizes(boxes, extents, d, points):
    """Each box's shell entries (``_row_of``): its grown extent's cells or points
    less the hole."""
    lo, hi = boxes[:, 0, :d], boxes[:, 1, :d]
    full = np.prod(extents[:, 1, :d] - extents[:, 0, :d] + points, axis=1)
    hole = np.prod(np.maximum(hi - lo - points, 0), axis=1)
    return full - hole


_ROW_MOST = tack.constant(32)
# The boxes a row keeps (at most _ROW_MOST): a launch's argument, so a test can make
# rows overflow onto the per-entry search.
_row_most = int(_ROW_MOST)


@tack.func
def _row_of(same, ids, row_starts, n, r, points):
    """Row ``r`` (along x) of the boxes' grown extents, box ``b``'s rows from
    ``row_starts[b]``: its box ``j``, its ``(q1, q2)``, its extent along x and
    where the hole (``_hole``) starts in it and its size there (0 where the row
    misses the hole)."""
    b = _entry(row_starts, n, r)
    j = ids[b]
    local = r - row_starts[b]
    nx, ax, hx = _hole(same, j, 0, points)
    ny, ay, hy = _hole(same, j, 1, points)
    nz, az, hz = _hole(same, j, 2, points)
    y = local % ny
    z = local // ny
    skip = 0 * hx
    if hx > 0 and hy > 0 and hz > 0 and y >= ay and y < ay + hy and z >= az and z < az + hz:
        skip = hx
    return j, same.elo[3 * j + 1] + y, same.elo[3 * j + 2] + z, nx, ax, skip


@tack.kernel
def _shell_rows(same, ids, row_starts, n, points, sizes):
    # Each row's entries in the boxes' shells: its extent less the hole.
    for r in range(sizes.shape[0]):
        j, q1, q2, nx, ax, skip = _row_of(same, ids, row_starts, n, r, points)
        sizes[r] = nx - skip


def _shell_layout(same, ids, extents, d, points, device):
    """The rows of boxes ``ids``' shells (``_hole``): each box's first row (host
    and device) and, on the device, each row's first entry, x fastest, in the
    order the shells were enumerated entry by entry."""
    spans = np.ones((len(ids), 3), np.int64)
    spans[:, :d] = extents[:, 1, :d] - extents[:, 0, :d] + points
    row_starts = np.concatenate([[0], np.cumsum(spans[:, 1] * spans[:, 2])]).astype(np.int64)
    rows = int(row_starts[-1])
    with device:
        row_starts_d = tack.array(row_starts, tack.i64)
        entries = tack.empty((rows + 1,), tack.i64)
        _shell_rows(same, tack.array(ids, tack.i64), row_starts_d, len(ids), points, entries[:rows])
        exclusive_scan(entries, entries, rows, close=True, total=False)
    return rows, row_starts_d, entries


@tack.kernel
def _ghost_cells_of(same, coarse, has_coarse, r0, r1, r2, ids, row_starts, n, rows,
                    entry_starts, most, targets, groups, places):
    # One thread a row (along x) of the boxes' shells (`_row_of`): each entry a
    # ghost cell's target place and its one source, a sibling's (the lowest
    # holding it) else the coarse cell's; -1 targets for the boxes' own cells, -1
    # groups for ghosts nothing holds (hidden). The siblings meeting the row are
    # found once (`row_boxes`), so an entry only scans them; per entry, decoding
    # and the bins' search were 0.5 s of AMR-Wind's 47M shell cells.
    for r in range(rows):
        j, q1, q2, nx, ax, skip = _row_of(same, ids, row_starts, n, r, 0)
        x0 = same.elo[3 * j]
        big = same.big
        found = tack.local_array(tack.i64, _ROW_MOST)
        count = same.row_boxes(q1, q2, x0, x0 + nx - 1, 0, j, most, found)
        e = entry_starts[r]
        for x in range(nx):
            if skip == 0 or x < ax or x >= ax + skip:
                q0 = x0 + x
                target = -1
                group = -1
                place = 0 * j
                if same.holds(j, q0, q1, q2, 0) == 0:
                    target = same.place(j, q0, q1, q2, 0)
                    s = same.pick(found, count, q0, 0)
                    if count < 0:
                        s = same.find(q0, q1, q2, 0, j, big)
                    if s >= 0:
                        group = same.group[s]
                        place = same.place(s, q0, q1, q2, 0)
                    elif has_coarse == 1:
                        c0 = q0 // r0
                        c1 = q1 // r1
                        c2 = q2 // r2
                        t = coarse.find(c0, c1, c2, 0, -1,
                                        coarse.big)
                        if t >= 0:
                            group = coarse.group[t]
                            place = coarse.place(t, c0, c1, c2, 0)
                targets[e] = target
                groups[e] = group
                places[e] = place
                e += 1


@tack.kernel
def _ghost_points_of(same, coarse, has_coarse, r0, r1, r2, den, scale, ids, row_starts, n,
                     rows, entry_starts, most, write, starts, counts, targets, groups, places,
                     weights):
    # One thread a row (along x) of the boxes' shells (`_row_of`), each point its
    # sources' count (-1 not a target, 0 hidden) and, with ``write``, the sources
    # at ``starts``. A ghost point is a sibling's (the lowest holding it), else
    # interpolated in the coarse cell holding it by its corners' owners (the
    # lowest coarse box holding each); an own point a lower sibling also holds is
    # that sibling's. Weights are integer numerators over ``den`` (the ratios'
    # product) times ``scale``, so a group's levels share one denominator and no
    # device needs f64. The siblings meeting the row are found once.
    for r in range(rows):
        j, q1, q2, nx, ax, skip = _row_of(same, ids, row_starts, n, r, 1)
        x0 = same.elo[3 * j]
        big = same.big
        found = tack.local_array(tack.i64, _ROW_MOST)
        count = same.row_boxes(q1, q2, x0, x0 + nx - 1, 1, j, most, found)
        e = entry_starts[r]
        for x in range(nx):
            if skip == 0 or x < ax or x >= ax + skip:
                q0 = x0 + x
                points = -1
                at = starts[e] if write == 1 else 0 * e
                s = same.pick(found, count, q0, 1)
                if same.holds(j, q0, q1, q2, 1) == 1:
                    if count < 0:
                        s = same.find(q0, q1, q2, 1, j, j)
                    elif s >= j:
                        s = -1                  # only a lower sibling's
                    if s >= 0:
                        points = 1
                        if write == 1:
                            targets[e] = same.place(j, q0, q1, q2, 1)
                            groups[at] = same.group[s]
                            places[at] = same.place(s, q0, q1, q2, 1)
                            weights[at] = den * scale
                else:
                    points = 0
                    if write == 1:
                        targets[e] = same.place(j, q0, q1, q2, 1)
                    if count < 0:
                        s = same.find(q0, q1, q2, 1, j, big)
                    if s >= 0:
                        points = 1
                        if write == 1:
                            groups[at] = same.group[s]
                            places[at] = same.place(s, q0, q1, q2, 1)
                            weights[at] = den * scale
                    elif has_coarse == 1:
                        points = _coarse_corners(coarse, q0, q1, q2, r0, r1, r2, scale, big,
                                                 write, at, groups, places, weights)
                if write == 0:
                    counts[e] = points
                e += 1


@tack.func
def _coarse_corners(coarse, q0, q1, q2, r0, r1, r2, scale, big, write, at, groups, places,
                    weights):
    """A ghost point no sibling holds: interpolated in the coarse cell holding it
    (the lowest coarse box's), each corner with a weight by its owner (the lowest
    coarse box holding it); written at ``at`` with ``write``. Its number of
    sources, 0 where no coarse box holds it."""
    count = 0 * q0
    t = coarse.find_scaled(q0, q1, q2, r0, r1, r2)
    if t >= 0:
        # The coarse cell: q // r, kept within the box; q's place in it.
        c0 = min(max(q0 // r0, coarse.lo[3 * t]), coarse.hi[3 * t] - 1)
        c1 = q1 - q1
        c2 = q2 - q2
        if coarse.d > 1:
            c1 = min(max(q1 // r1, coarse.lo[3 * t + 1]), coarse.hi[3 * t + 1] - 1)
        if coarse.d > 2:
            c2 = min(max(q2 // r2, coarse.lo[3 * t + 2]), coarse.hi[3 * t + 2] - 1)
        t0 = q0 - c0 * r0
        t1 = q1 - c1 * r1
        t2 = q2 - c2 * r2
        corners = 1
        for a in range(coarse.d):
            corners = corners * 2
        for c in range(corners):
            a0 = c & 1
            a1 = (c >> 1) & 1
            a2 = (c >> 2) & 1
            w = t0 if a0 == 1 else r0 - t0
            if coarse.d > 1:
                w = w * (t1 if a1 == 1 else r1 - t1)
            if coarse.d > 2:
                w = w * (t2 if a2 == 1 else r2 - t2)
            if w > 0:
                k0 = c0 + a0
                k1 = c1 + a1 if coarse.d > 1 else c1
                k2 = c2 + a2 if coarse.d > 2 else c2
                if write == 1:
                    # The corner's owner: only the writing pass needs it. A level's
                    # boxes do not overlap, so one strictly inside t is t's alone;
                    # only one on t's faces is searched for.
                    inside = 1 if k0 > coarse.lo[3 * t] and k0 < coarse.hi[3 * t] else 0
                    if coarse.d > 1 and (k1 <= coarse.lo[3 * t + 1]
                                         or k1 >= coarse.hi[3 * t + 1]):
                        inside = 0
                    if coarse.d > 2 and (k2 <= coarse.lo[3 * t + 2]
                                         or k2 >= coarse.hi[3 * t + 2]):
                        inside = 0
                    owner = t
                    if inside == 0:
                        owner = coarse.find(k0, k1, k2, 1, -1, coarse.big)
                    groups[at + count] = coarse.group[owner]
                    places[at + count] = coarse.place(owner, k0, k1, k2, 1)
                    weights[at + count] = w * scale
                count += 1
    return count


_MOST_FINE = tack.constant(64)


#: ``Ghosts.REFINEDCELL`` as the kernels test it.
_REFINED = tack.constant(int(Ghosts.REFINEDCELL), tack.i32)


def _ratio3(amr, level):
    r = np.ones(3, np.int64)
    r[:amr.dimension] = np.asarray(amr.ratios[level], np.int64)[:amr.dimension]
    return r


def _tables(amr, groups, extents, g):
    """Each level's ``_LevelBoxes`` on group ``g``'s device, made when first asked."""
    made = {}

    def table(level):
        if level not in made:
            made[level] = _LevelBoxes(amr, groups, extents, level, groups.blocks.device(g))
        return made[level]
    return table


class _Part:
    """A group's rows of a fill, on the group's device: ``targets`` (places in the
    group's arrays), CSR ``offsets`` into the sources, each a source ``groups``
    and ``places`` (that group's arrays') with weight ``numerators / den``,
    integers, so no device needs f64 to hold them; all of one integer type, i32
    where they fit (``ghost_cells``') or i64."""

    def __init__(self, targets, offsets, groups, places, numerators, den):
        self.targets, self.offsets = targets, offsets
        self.groups, self.places, self.numerators = groups, places, numerators
        self.den = int(den)
        self.rows = int(targets.shape[0])

    @classmethod
    def empty(cls, idt=tack.i64):
        none = tack.zeros((0,), idt)
        return cls(none, tack.zeros((1,), idt), none, none, none, 1)


@tack.kernel
def _one_source_flags(targets, groups, kept, gone):
    # A target with its source (kept), or with none (gone: hidden).
    for e in range(targets.shape[0]):
        kept[e] = 1 if targets[e] >= 0 and groups[e] >= 0 else 0
        gone[e] = 1 if targets[e] >= 0 and groups[e] < 0 else 0


@tack.kernel
def _one_source_rows(targets, groups, places, kept, gone, rows, sources, at, hidden):
    # kept and gone scanned: each kept target and its source at its row, each gone
    # target among the hidden.
    for e in range(targets.shape[0]):
        if targets[e] >= 0:
            if groups[e] >= 0:
                k = kept[e]
                rows[k] = targets[e]
                sources[k] = groups[e]
                at[k] = places[e]
            else:
                hidden[gone[e]] = targets[e]


@tack.kernel
def _counted_flags(counts, kept, gone):
    # A target with sources (kept), with none (gone: hidden), or none (-1).
    for e in range(counts.shape[0]):
        kept[e] = 1 if counts[e] > 0 else 0
        gone[e] = 1 if counts[e] == 0 else 0


@tack.kernel
def _counted_rows(counts, targets, starts, kept, gone, rows, offsets, hidden):
    for e in range(counts.shape[0]):
        if counts[e] > 0:
            rows[kept[e]] = targets[e]
            offsets[kept[e]] = starts[e]
        elif counts[e] == 0:
            hidden[gone[e]] = targets[e]


def _one_source(targets, groups, places, idt=tack.i64):
    """The rows of targets with one source each (``targets`` -1 where an entry is
    none, ``groups`` -1 where nothing holds it), compacted on the current device:
    a ``_Part`` of weights 1, and the targets nothing holds, of integer type
    ``idt``."""
    n = int(targets.shape[0])
    if not n:
        return _Part.empty(idt), tack.zeros((0,), idt)
    kept = tack.empty((n,), idt)
    gone = tack.empty((n,), idt)
    _one_source_flags(targets, groups, kept, gone)
    rows = exclusive_scan(kept, kept, n)
    lost = exclusive_scan(gone, gone, n)
    out = [tack.empty((rows,), idt) for _ in range(3)]
    hidden = tack.empty((lost,), idt)
    _one_source_rows(targets, groups, places, kept, gone, *out, hidden)
    del kept, gone
    return _Part(out[0], tack.arange(rows + 1, dtype=idt), out[1], out[2],
                 tack.full((rows,), 1, idt), 1), hidden


def _counted(counts, targets, starts, m, sources, idt=tack.i64):
    """The rows of targets with ``counts`` sources each (-1 not a target, 0 hidden),
    their sources at ``starts`` (``m`` in all) of ``sources`` (``(groups, places,
    numerators, den)``), compacted on the current device: a ``_Part``, and the
    targets nothing holds, of integer type ``idt``."""
    n = int(counts.shape[0])
    if not n:
        return _Part.empty(idt), tack.zeros((0,), idt)
    kept = tack.empty((n,), idt)
    gone = tack.empty((n,), idt)
    _counted_flags(counts, kept, gone)
    rows = exclusive_scan(kept, kept, n)
    lost = exclusive_scan(gone, gone, n)
    targets_out = tack.empty((rows,), idt)
    offsets = tack.full((rows + 1,), m, idt)
    hidden = tack.empty((lost,), idt)
    _counted_rows(counts, targets, starts, kept, gone, targets_out, offsets, hidden)
    groups, places, numerators, den = sources
    return _Part(targets_out, offsets, groups[:m] if m else groups[:0],
                 places[:m] if m else places[:0], numerators[:m] if m else numerators[:0],
                 den), hidden


@tack.kernel
def _clamped(counts, sizes):
    for e in range(counts.shape[0]):
        sizes[e] = max(counts[e], 0)


def _index_type(amr, groups, extents):
    """i32 where every place in any group's grown arrays (of every rank: the gathered
    starts), and in this rank's groups' arrays with the sources they may stage after
    them (a cell's one, a point's up to eight, of its boxes' grown entries), fits
    one; else i64."""
    d = amr.dimension
    most = 0
    for level in range(amr.num_levels):
        ext = np.asarray(extents[level], np.int64).reshape(-1, 2, 3)
        if not len(ext):
            continue
        span = ext[:, 1, :d] - ext[:, 0, :d]
        most = max(most, int((groups.cell_base[level] + np.prod(span, axis=1)).max()),
                   int((groups.point_base[level] + np.prod(span + 1, axis=1)).max()))
    mine = [extents[level][k] for level, k in groups.local]
    entries = sum(int(np.prod(e[1, :d] - e[0, :d] + 1)) for e in mine)
    return tack.i32 if most + 9 * entries < 2**31 - 1 else tack.i64


def _ghost_parts(amr, groups, extents):
    """Every group's ghost-cell and ghost-point fills' parts (``_Part``s) and its
    hidden cells and points (places in its arrays), on the group's device: each
    level's boxes' shells are found by `_ghost_cells_of` and `_ghost_points_of` (a
    thread a row of the shells)
    into views of arrays for the whole group, then compacted there. Nothing is
    read back but totals: reading the sources back, assembling them in NumPy and
    uploading them again was 4.2 s of AMR-Wind's five levels. Every place, count
    and offset is an i32 where every group's arrays, with the sources a group
    stages after them, are indexed by one (`_index_type`), else an i64: the
    bookkeeping was 1.2 times the output on AMR-Wind in i64."""
    blocks, d = groups.blocks, amr.dimension
    cell_parts, point_parts, hidden = {}, {}, {}
    idt = _index_type(amr, groups, extents)
    for g in blocks.local:
        device = blocks.device(g)
        table = _tables(amr, groups, extents, g)
        runs = []
        for level in range(amr.num_levels):
            places, ids = groups.boxes(g, level)
            if places:
                own, ext = amr._boxes[level][ids], extents[level][ids]
                runs.append((level, ids, _shell_sizes(own, ext, d, 0),
                             _shell_sizes(own, ext, d, 1)))
        # The point weights' common denominator: each level's ratios' product
        # divides it, so a weight is the same rational, rounded alike.
        dens = [int(np.prod(_ratio3(amr, level - 1)[:d])) if level else 1
                for level, *_ in runs]
        den = int(np.lcm.reduce(dens)) if dens else 1
        ncells = sum(int(r[2].sum()) for r in runs)
        npoints = sum(int(r[3].sum()) for r in runs)
        with device:
            targets = tack.empty((ncells,), idt)
            sources = tack.empty((ncells,), idt)
            places = tack.empty((ncells,), idt)
            counts = tack.empty((npoints,), tack.i32)       # at most 8, or -1
            point_targets = tack.full((npoints,), -1, idt)
            one = tack.zeros((1,), idt)
            launches = []
            a = b = 0
            for (level, ids, cell_sizes, point_sizes), level_den in zip(runs, dens):
                same = table(level)
                coarse = table(level - 1) if level else same
                r = _ratio3(amr, level - 1) if level else np.ones(3, np.int64)
                ids_d = tack.array(ids, tack.i64)
                ext = extents[level][ids]
                k = int(cell_sizes.sum())
                if k:
                    rows, row_starts, entries = _shell_layout(same, ids, ext, d, 0, device)
                    _ghost_cells_of(same, coarse, int(level > 0), *map(int, r), ids_d,
                                    row_starts, len(ids), rows, entries, _row_most,
                                    targets[a:a + k],
                                    sources[a:a + k], places[a:a + k])
                a += k
                k = int(point_sizes.sum())
                rows, row_starts, entries = 0, None, None
                if k:
                    rows, row_starts, entries = _shell_layout(same, ids, ext, d, 1, device)
                    _ghost_points_of(same, coarse, int(level > 0), *map(int, r), level_den,
                                     den // level_den, ids_d, row_starts, len(ids), rows,
                                     entries, _row_most, 0, one, counts[b:b + k], one, one,
                                     one, one)
                launches.append((level, same, coarse, r, level_den, ids_d, row_starts, len(ids),
                                 rows, entries, b, k))
                b += k
            cell_parts[g], hidden_cells = _one_source(targets, sources, places, idt)
            del targets, sources, places
            starts = tack.empty((max(npoints, 1),), idt)
            if npoints:
                _clamped(counts, starts)
            m = exclusive_scan(starts, starts, npoints)
            point_sources = [tack.empty((max(m, 1),), idt) for _ in range(3)]
            for (level, same, coarse, r, level_den, ids_d, row_starts, nb, rows, entries, b,
                 k) in launches:
                if k:
                    _ghost_points_of(same, coarse, int(level > 0), *map(int, r), level_den,
                                     den // level_den, ids_d, row_starts, nb, rows, entries,
                                     _row_most, 1,
                                     starts[b:b + k], counts[b:b + k],
                                     point_targets[b:b + k], *point_sources)
            point_parts[g], hidden_points = _counted(counts, point_targets, starts, m,
                                                     (*point_sources, den), idt)
            del counts, point_targets, starts
        hidden[g] = (hidden_cells, hidden_points)
    return cell_parts, point_parts, hidden


def _hidden_by_box(groups, hidden, kind):
    """Each local box's hidden entries of ``kind`` (``hidden``, `_ghost_parts`'), as
    its own indices on the host: only curvilinear boxes' positions need them."""
    c = 0 if kind == "cells" else 1
    out = {}
    for g in groups.blocks.local:
        members = groups.members[g]
        if not members:
            continue
        at = hidden[g][c].numpy()
        starts = groups.starts(g, kind)
        bounds = np.searchsorted(at, np.append(starts, np.iinfo(np.int64).max))
        for n, i in enumerate(members):
            out[i] = at[bounds[n]:bounds[n + 1]] - starts[n]
    return out


# -- ghost cells ----------------------------------------------------------------------

def amr_ghost_cells(amr, layers, fields):
    """``ghost_cells`` of an ``AMRDataSet``: each box grown by ``layers`` cells within
    its level's domain, its ghosts filled from its siblings or the coarser level."""
    grown = _grow(amr, layers, fields)
    marks = _grown_ghosts(amr, grown.groups, grown.extents, grown.hidden, grown.fills)
    # Only curvilinear boxes' positions need their hidden points, on the host.
    hidden_points = _hidden_by_box(grown.groups, grown.hidden, "points") if grown.need else {}
    d = amr.dimension
    none = np.zeros(0, np.int64)
    out = [[] for _ in range(amr.num_levels)]
    for i, level, k, piece, box, ext in grown.boxes:
        out[level].append(_grown_box(piece, grown.groups.devices[i], box, ext, d,
                                     grown.arrays[i], grown.names, grown.positions[i],
                                     hidden_points.get(i, none), marks[i]))
    return AMRDataSet._grown(amr, out, grown.extents, int(layers), grown.fills)


def amr_ghost_box_set(amr, layers, fields):
    """The box set of ``ghost_cells(amr, layers)``, made as one dataset: its boxes
    grown, their values and marks the fill's arrays joined (each group's one buffer,
    so no copy), positions each grown box's image's, as the grown hierarchy's boxes
    have them, without making a dataset a box (``_grown_box``: on AMR-Wind's 15,598
    boxes most of ghost_cells' time outside its kernels). Image boxes on one device a
    rank."""
    from tack.dataset.algorithms.ghost_cells import _kind
    from tack.dataset.box_set import (
        BoxSetTopology,
        _BoxSetPoints,
        _bucket_shift,
        _buckets,
        _parts,
        box_set,
    )
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.ghosts import Ghosts
    from tack.dataset.spaces import H1, Constant, Values

    # Collective, as the box set's: every rank's device, element type and fields,
    # for a rank without boxes.
    _parts(amr)
    grown = _grow(amr, layers, fields)
    if grown.need or len(grown.groups.blocks.local) > 1:
        raise NotImplementedError("a grown box set takes image boxes on one device a rank")
    marks = _grown_ghosts(amr, grown.groups, grown.extents, grown.hidden, grown.fills)
    if not grown.boxes:
        return box_set(amr, fields)                 # a rank without boxes: empty, its schema
    d = amr.dimension
    rows, cells, levels, order = [], [], [], []
    for i, level, k, piece, box, ext in grown.boxes:
        c = piece.geometry.values
        own, (low, high) = box[0].tolist(), ext.tolist()
        origin = [o - (own[a] - low[a]) * c._spacing[a] if a < d else o - 0.0
                  for a, o in enumerate(c._origin)]
        dims = [high[a] - low[a] + 1 if a < d else 1 for a in range(3)]
        rows.append((*origin, *c._spacing, *dims))
        cells.append([max(n - 1, 1) if a < d else 1 for a, n in enumerate(dims)])
        levels.append(level)
        order.append(i)
    pieces = [piece for _, _, _, piece, _, _ in grown.boxes]
    device = grown.groups.devices[order[0]] if order else None
    dtype = pieces[0].dtype if pieces else tack.get_default_float()
    rows = np.asarray(rows, np.float64).reshape(-1, 9)
    cells = np.asarray(cells, np.int64).reshape(-1, 3)
    with device:
        topology = BoxSetTopology(cells, d, device)
        topology.box_levels = np.asarray(levels, np.int64)
        topology.box_lo = np.asarray([ext[0] for _, _, _, _, _, ext in grown.boxes],
                                     np.int64).reshape(-1, 3)
        live = np.arange(3) < d
        points = np.prod(np.where(live, cells + 1, 1), axis=1)
        starts = np.concatenate([[0], np.cumsum(points)]).astype(np.int64)
        shift = _bucket_shift(starts)
        positions = _BoxSetPoints(
            tack.array(starts, tack.i64),
            tack.array(rows[:, 0:3].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 3:6].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 6:9].reshape(-1).astype(np.int64), tack.i64),
            tack.array(_buckets(starts, shift), tack.i64), shift, dtype)
        data = DataSet(topology, positions, dtype=dtype, **pieces[0]._frame())
        for name in grown.names:
            field = pieces[0].fields[name]
            kind = _kind(field)
            if isinstance(field.space, Values):
                space = Values(data, field.space.on)
            else:
                space = Constant(data) if kind == "cells" else H1(data)
            data.fields[name] = Field(space, arrays._joined(
                [grown.arrays[i][name] for i in order]), field.unit)
        data.ghosts = Ghosts(cells=arrays._joined([marks[i].cells for i in order]),
                             points=arrays._joined([marks[i].points for i in order]))
    return data


class _Grown:
    """What ``_grow`` made: the groups and extents, the fills, the carried names, each
    box's filled arrays and (grids other than images) positions, the hidden places,
    and ``boxes`` as ``(place, level, k, piece, box, extent)``."""

    def __init__(self, **parts):
        self.__dict__.update(parts)


def _grow(amr, layers, fields):
    """Every local box grown by ``layers`` cells within its level's domain and its
    arrays filled from its siblings or the coarser level (``_Grown``)."""
    from tack.dataset.algorithms.ghost_cells import _carried, _kind

    if amr.layers:
        raise ValueError("the hierarchy already has ghost cells; give ghost_cells the "
                         "hierarchy without them")
    d = amr.dimension
    pieces = [box for _, box in amr]
    names = []
    common_origin(amr._as_pieces(), "ghost_cells of an AMRDataSet",  # agreed in its gather
                  check=lambda: names.extend(_carried(pieces, fields, "ghost_cells")),
                  units_of=lambda: field_units("ghost_cells of an AMRDataSet", pieces, names))
    extents = []
    for level in range(amr.num_levels):
        lo, hi = amr.level_domain(level)
        grown = amr._boxes[level].copy()
        grown[:, 0, :d] = np.maximum(grown[:, 0, :d] - layers, lo[:d])
        grown[:, 1, :d] = np.minimum(grown[:, 1, :d] + layers, hi[:d])
        extents.append(grown)
    groups = _Groups(amr, extents)
    cell_parts, point_parts, hidden = _ghost_parts(amr, groups, extents)
    fills = {"cells": _Fill(groups, "cells", cell_parts),
             "points": _Fill(groups, "points", point_parts)}

    # The grown boxes: own values placed, ghosts filled; positions too, for grids
    # whose positions are not an image's.
    # Only grids other than images read positions (an image keeps its lattice), but
    # an image box can be a source of their ghosts: all or none, over every rank.
    need = any(amr.world._allgather(
        any(not isinstance(piece.geometry.values, UniformCoordinates) for piece in pieces)))
    grown_boxes, arrays_by_kind, positions = [], [], []
    grown = _GroupArrays(groups, fills)
    # A device's boxes' values in one launch where they are views of one array.
    placed = [{} for _ in pieces]
    for name in names:
        for g in groups.blocks.local:
            members = groups.members[g]
            if members:
                with groups.blocks.device(g):
                    views = grown.placed(g, name, _kind(pieces[members[0]].fields[name]),
                                         [pieces[i].fields[name].values for i in members],
                                         amr, extents)
                for i, view in zip(members, views or ()):
                    placed[i][name] = view
    for i, ((level, k), piece) in enumerate(zip(groups.local, pieces)):
        box, ext = amr._boxes[level][k], extents[level][k]
        with groups.devices[i]:
            assembled = placed[i]
            for name in names:
                if name in assembled:
                    continue
                kind = _kind(piece.fields[name])
                assembled[name] = _placed(piece.fields[name].values, kind, box, ext, d,
                                          functools.partial(grown.view, i, name, kind))
            positions.append(tack.array(_placed_host(piece.positions(), "points", box, ext, d),
                                        tack.vec3(piece.dtype)) if need else None)
        arrays_by_kind.append(assembled)
        grown_boxes.append((i, level, k, piece, box, ext))
    # Each field's kind, as a rank with boxes knows it: a rank without any runs the
    # same fills, with nothing of its own to put in them.
    mine = [_kind(pieces[0].fields[name]) for name in names] if pieces else None
    kinds = next((k for k in amr.world._allgather(mine) if k is not None), [])
    for i, kind in enumerate(kinds):
        fills[kind].run([arrays[names[i]] for arrays in arrays_by_kind])
    if need:
        fills["points"].run(positions)
    return _Grown(groups=groups, extents=extents, fills=fills, names=names,
                  arrays=arrays_by_kind, positions=positions, hidden=hidden, need=need,
                  boxes=grown_boxes)




def _placed_host(values, kind, box, ext, d):
    """A box's host values (``(n,)`` or ``(n, w)``) placed in arrays of the grown
    extent, zeros elsewhere."""
    values = np.asarray(values)
    extra = values.shape[1:]
    if kind == "cells":
        own, grown = box[1, :d] - box[0, :d], ext[1, :d] - ext[0, :d]
    else:
        own, grown = box[1, :d] - box[0, :d] + 1, ext[1, :d] - ext[0, :d] + 1
    out = np.zeros(tuple(int(v) for v in grown[::-1]) + extra, values.dtype)
    start = box[0, :d] - ext[0, :d]
    region = tuple(slice(int(s), int(s + n)) for s, n in zip(start[::-1], own[::-1]))
    out[region] = values.reshape(tuple(int(v) for v in own[::-1]) + extra)
    return out.reshape((-1, *extra))


class _GroupArrays:
    """The grown boxes' arrays, a group's (``_Groups``: a rank's boxes on a device) in
    one buffer per field, each box's a view of it in the group's order, with room
    after them for the sources the fill stages from other groups: the form
    ``_Fill.run`` fills in place, and ``update_ghosts`` again after."""

    def __init__(self, groups, fills):
        self.groups, self.fills, self.buffers = groups, fills, {}
        self.group_of = {i: g for g in groups.blocks.local for i in groups.members[g]}
        self.starts = {kind: {i: int(start) for g in groups.blocks.local
                              for i, start in zip(groups.members[g], groups.starts(g, kind))}
                       for kind in ("cells", "points")}

    def buffer(self, g, name, kind, dtype):
        """Group ``g``'s zeroed buffer for ``name``, made when first asked, with room
        for the fill's staged sources after the boxes'."""
        key = (g, name)
        if key not in self.buffers:
            extra = self.fills[kind].boxes[g]["m"]
            self.buffers[key] = arrays._with_room(
                tack.zeros((self.groups.size(g, kind) + extra,), dtype), extra)
        return self.buffers[key]

    def view(self, i, name, kind, values, n):
        """Box ``i``'s zeroed array of ``n`` entries for ``name``: its stretch of the
        group's buffer, made at the group's first box; a new array where a box's
        type differs from the group's."""
        buffer = self.buffer(self.group_of[i], name, kind, values.dtype)
        if buffer.dtype != values.dtype:
            return tack.zeros((n,), values.dtype)
        start = self.starts[kind][i]
        return buffer[start:start + n]

    def placed(self, g, name, kind, values, amr, extents):
        """Group ``g``'s boxes' ``values`` (of ``name``, its members' in order) placed
        in their grown extents, zeros elsewhere, by one launch (`_place_rows`), as
        views of the group's buffer: where the values are one stretch of an array
        (`arrays._joined_view`, as `vtk_to_dataset` and `in_device_buffers` lay a
        hierarchy out), each box's its own entries; else None, for `_placed` box by
        box (one launch a box was 1.3 s of AMR-Wind's five levels)."""
        if kind is None or any(type(v) is not tack.Array or v.ndim != 1 for v in values):
            return None
        groups, d = self.groups, amr.dimension
        members = groups.members[g]
        where = [groups.local[i] for i in members]
        own = np.stack([amr._boxes[level][k] for level, k in where])
        grown = np.stack([extents[level][k] for level, k in where])
        extra = int(kind == "points")
        sizes = np.ones((len(where), 3), np.int64)
        sizes[:, :d] = own[:, 1, :d] - own[:, 0, :d] + extra
        spans = np.ones((len(where), 3), np.int64)
        spans[:, :d] = grown[:, 1, :d] - grown[:, 0, :d] + extra
        if any(int(v.shape[0]) != int(n) for v, n in zip(values, sizes.prod(axis=1))):
            return None                     # an order-2 field's values go past its points
        joined = arrays._joined_view(values)
        if joined is None:
            return None
        buffer = self.buffer(g, name, kind, joined.dtype)
        if buffer.dtype != joined.dtype:
            return None
        offset = np.zeros((len(where), 3), np.int64)
        offset[:, :d] = own[:, 0, :d] - grown[:, 0, :d]
        starts = groups.starts(g, kind).astype(np.int64)
        sources = np.concatenate([[0], np.cumsum(sizes.prod(axis=1))]).astype(np.int64)
        row_starts = np.concatenate([[0], np.cumsum(sizes[:, 1] * sizes[:, 2])]).astype(np.int64)
        table = np.ascontiguousarray(np.concatenate([spans[:, :2], offset, sizes[:, :2]],
                                                    axis=1))
        if row_starts[-1]:
            _place_rows(int(row_starts[-1]), len(where), tack.array(row_starts, tack.i64),
                        tack.array(starts, tack.i64), tack.array(table, tack.i64),
                        tack.array(sources[:-1], tack.i64), joined, buffer)
        return buffer._row_views(np.append(starts, groups.size(g, kind)))


def _placed(values, kind, box, ext, d, out_of=None):
    """A box's values placed in an array of the grown extent, zeros elsewhere, on the
    device (through the host it was 3.6 s of AMR-Wind's five levels); the array
    ``out_of(values, n)`` gives, zeroed, where given."""
    extra = 1 if kind == "points" else 0
    own = np.ones(3, np.int64)
    grown = np.ones(3, np.int64)
    start = np.zeros(3, np.int64)
    own[:d] = box[1, :d] - box[0, :d] + extra
    grown[:d] = ext[1, :d] - ext[0, :d] + extra
    start[:d] = box[0, :d] - ext[0, :d]
    values = arrays.materialize(_point_values(values, int(np.prod(own))))
    n = int(np.prod(grown))
    out = tack.zeros((n,), values.dtype) if out_of is None else out_of(values, n)
    if values.shape[0]:
        _place_into(values, out, *map(int, own[:2]), *map(int, grown[:2]), *map(int, start))
    return out


@tack.kernel
def _place_rows(rows, count, row_starts, starts, table, sources, values, out):
    # One thread a row (along x) of the boxes' own entries: box b's rows from
    # row_starts[b] (count boxes, rows in all), its values from sources[b] of
    # ``values``, its grown array from starts[b] of ``out``. table[b]: the grown
    # extent along x and y, where the box starts in it (x, y, z), and the box's
    # extent along x and y.
    for r in range(rows):
        a = 0
        b = count - 1
        while a < b:
            m = (a + b + 1) // 2
            if row_starts[m] <= r:
                a = m
            else:
                b = m - 1
        local = r - row_starts[a]
        nx = table[a, 5]
        y = local % table[a, 6]
        z = local // table[a, 6]
        at = starts[a] + table[a, 2] + table[a, 0] * ((y + table[a, 3]) +
                                                      table[a, 1] * (z + table[a, 4]))
        source = sources[a] + local * nx
        for x in range(nx):
            out[at + x] = values[source + x]


@tack.kernel
def _place_into(values, out, nx, ny, gx, gy, sx, sy, sz):
    for k in range(values.shape[0]):
        i = k % nx
        j = (k // nx) % ny
        m = k // (nx * ny)
        out[(i + sx) + gx * ((j + sy) + gy * (m + sz))] = values[k]


def _grown_box(piece, device, box, ext, d, assembled, names, positions, hidden_points, ghosts):
    """The box grown to ``ext``: its topology, geometry and fields, with its marks
    (``ghosts``, `_grown_ghosts`'); ``hidden_points`` its points nothing filled."""
    from tack.dataset.algorithms.ghost_cells import _kind

    # Plain Python numbers, not NumPy's: a box is a few dozen of them, and NumPy's
    # small-array calls were a good part of a box's cost.
    own, (low, high) = box[0].tolist(), ext.tolist()
    dims = tuple(high[a] - low[a] + 1 for a in range(d))
    # Every part is made here, consistent: assembled without the constructors'
    # checks of each (AMR-Wind's grown boxes are 15,598).
    num_points, num_cells = math.prod(dims), math.prod(n - 1 for n in dims)
    topology = StructuredTopology._assembled(
        dims, tuple(low[:d]), ids.choose(piece.topology.id_dtype, max(num_points, 12 * num_cells)),
        backend_of(device))
    coordinates = piece.geometry.values
    if isinstance(coordinates, UniformCoordinates):          # axis-aligned, as boxes are
        spacing = coordinates._spacing
        origin = tuple(o - (own[a] - low[a]) * spacing[a] if a < d else o - 0.0
                       for a, o in enumerate(coordinates._origin))
        geometry = UniformCoordinates._assembled(dims + (1,) * (3 - d), origin, spacing,
                                                 coordinates.dtype, device)
    else:
        grid = positions.numpy().reshape(-1, 3).astype(np.float64)
        grid = _extrapolated(grid, hidden_points, dims)
        if isinstance(coordinates, CartesianProduct):
            shaped = grid.reshape((*reversed(dims), 3))
            axes = []
            for a in range(3):
                if a < d:
                    moved = np.moveaxis(shaped[..., a], d - 1 - a, -1)
                    axes.append(np.median(moved.reshape(-1, dims[a]), axis=0))
                else:
                    axes.append(np.asarray(
                        arrays.to_host((coordinates.x, coordinates.y, coordinates.z)[a]),
                        np.float64))
            geometry = CartesianProduct(*axes, dtype=coordinates.dtype, device=device)
        else:
            with device:
                geometry = tack.array(grid.astype(piece.dtype.numpy_dtype), tack.vec3(piece.dtype))
    entries = []
    for name in names:
        field = piece.fields[name]
        if _kind(field) == "points":
            space = H1(topology) if isinstance(field.space, H1) else Values(topology, "points")
        else:
            space = Constant(topology) if isinstance(field.space, Constant) else \
                Values(topology, "cells")
        entries.append((_split_key(name)[0], Field._assembled(space, assembled[name],
                                                              field.unit)))
    return DataSet._assembled(topology, Field._assembled(H1(topology), geometry, piece.unit),
                              entries,
                              ghosts, origin=piece.origin, time=piece.time,
                              time_unit=piece.time_unit)


_DUPLICATE = {"cells": Ghosts.DUPLICATECELL, "points": Ghosts.DUPLICATEPOINT}
_HIDDEN = {"cells": Ghosts.HIDDENCELL, "points": Ghosts.HIDDENPOINT}


def _grown_ghosts(amr, groups, extents, hidden, fills):
    """Each local box's grown marks, ``{place: Ghosts}``, made on its group's device:
    each kind of mark one array a group, its boxes' views of it in the group's
    order, as the constructor lays them out. One launch a kind places the boxes'
    own marks and marks their ghosts duplicates (`_grown_own_marks`); the refined
    bits are set where a finer box, coarsened, meets a grown box, by the
    constructor's pairs and rows (`_box_pairs.pairs`, `amr._mark`; on a box's own
    entries they are set already, so setting them again changes nothing); the
    hidden bits where the fills found no source (``hidden[g]``, `_ghost_parts`'
    places in the group's arrays, which are laid out as the marks are), and where
    a source is hidden (`_hidden_sources`, through ``fills``). Only the box lists
    are on the host."""
    d = amr.dimension
    out, wholes, any_hidden = {}, {}, {"cells": False, "points": False}
    for g in groups.blocks.local:
        members = groups.members[g]
        if not members:
            continue
        where = [groups.local[i] for i in members]
        own = np.stack([amr._boxes[level][k] for level, k in where])
        grown = np.stack([extents[level][k] for level, k in where])
        levels = np.asarray([level for level, _ in where])
        views = {}
        with groups.blocks.device(g):
            for c, kind in enumerate(("cells", "points")):
                extra = int(kind == "points")
                sizes = np.ones((len(where), 3), np.int64)
                sizes[:, :d] = own[:, 1, :d] - own[:, 0, :d] + extra
                spans = np.ones((len(where), 3), np.int64)
                spans[:, :d] = grown[:, 1, :d] - grown[:, 0, :d] + extra
                offset = np.zeros((len(where), 3), np.int64)
                offset[:, :d] = own[:, 0, :d] - grown[:, 0, :d]
                starts = np.concatenate([[0], np.cumsum(spans.prod(axis=1))]).astype(np.int64)
                sources = np.concatenate([[0], np.cumsum(sizes.prod(axis=1))]).astype(np.int64)
                whole = tack.empty(int(starts[-1]), tack.u8)
                if len(whole):
                    given = _joined_marks([getattr(groups.pieces[i].ghosts, kind, None)
                                           for i in members], sources)
                    table = np.ascontiguousarray(np.concatenate([spans[:, :2], offset, sizes],
                                                                axis=1))
                    row_starts = np.concatenate([[0], np.cumsum(spans[:, 1] * spans[:, 2])])
                    _grown_own_marks(int(row_starts[-1]), len(where),
                                     tack.array(row_starts.astype(np.int64), tack.i64),
                                     tack.array(starts, tack.i64), tack.array(table, tack.i64),
                                     tack.array(sources, tack.i64), given, _DUPLICATE[kind],
                                     whole)
                for level in np.unique(levels):
                    here = np.flatnonzero(levels == level)
                    level_starts = tack.array(starts[here], tack.i64)
                    for bit, what, boxes, closed, lower in amr._covers(int(level)):
                        if what != kind or lower:
                            continue        # the siblings' DUPLICATEPOINT: a ghost has it
                        found = _box_pairs.pairs(grown[here], boxes, d, closed)
                        # ``lower`` is false: _part_rows reads no global ids.
                        _mark(whole, bit, found, d, closed, False, level_starts, level_starts)
                if len(whole) and not any_hidden[kind]:
                    # The boxes' own hidden entries: only they are sources.
                    found = tack.zeros((1,), tack.i32)
                    _any_bit(whole, int(_HIDDEN[kind]), found)
                    any_hidden[kind] = bool(found[0])
                at = hidden[g][c]
                if at.shape[0]:
                    _set_bits(at, _HIDDEN[kind], whole)
                views[kind] = whole._row_views(starts)
                wholes.setdefault(g, {})[kind] = whole
        for n, i in enumerate(members):
            out[i] = Ghosts._assembled(views["cells"][n], views["points"][n])
    for kind in ("cells", "points"):
        if any(amr.world._allgather(any_hidden[kind])):
            _hidden_sources(groups, fills[kind], kind, wholes)
    return out


def _hidden_sources(groups, fill, kind, wholes):
    """Marks hidden each entry of ``kind`` the fill gives a hidden source, in the
    groups' marks (``wholes[g][kind]``, in place): a ghost copied from a sibling's or
    the coarser level's hidden cell (a ghost point: from any hidden point it is
    interpolated from), so a ghost's mark says what its value is, as a box's own
    marks do. The marks' hidden bits are filled as values are, as 0 or 1 by weight;
    collective, as the fill is."""
    bit = int(_HIDDEN[kind])
    values, flags = [None] * len(groups.local), {}
    for g in groups.blocks.local:
        members = groups.members[g]
        n = groups.size(g, kind)
        with groups.blocks.device(g):
            m = fill.boxes[g]["m"]
            buffer = arrays._with_room(tack.zeros((n + m,), tack.f32), m)
            if members and n:
                _bit_flags(wholes[g][kind], bit, buffer)
                for i, view in zip(members, buffer._row_views(
                        np.append(groups.starts(g, kind), n))):
                    values[i] = view
            flags[g] = buffer
    fill.run(values)
    for g in groups.blocks.local:
        if groups.members[g] and groups.size(g, kind):
            with groups.blocks.device(g):
                _flagged_bits(flags[g], bit, wholes[g][kind])


def _joined_marks(given, sources):
    """The boxes' own marks of a kind end to end: one stretch of the array they are
    views of, as the constructor makes them, without a copy; else joined in a
    new array, zeros for a box without (``sources`` their CSR starts)."""
    if all(g is not None for g in given):
        joined = arrays._joined_view(given)
        if joined is not None:
            return joined
    parts = [g if g is not None else tack.zeros(int(b - a), tack.u8)
             for g, a, b in zip(given, sources[:-1], sources[1:])]
    return tack.concat(parts) if len(parts) > 1 else parts[0]


@tack.kernel
def _grown_own_marks(rows, count, row_starts, starts, table, sources, own, bit, marks):
    # One thread a row (along x) of the grown boxes' marks: box b's rows from
    # row_starts[b] (count boxes, rows in all), its marks from starts[b]. Each
    # mark is the box's own where it holds the entry, else ``bit``. table[b]: the
    # grown box's extent along x and y, where the box starts in it (x, y, z) and
    # its extent (x, y, z); its own marks start at sources[b] of ``own``. (A
    # thread a mark searched for its box 280M times on AMR-Wind: 2.2 s.)
    for r in range(rows):
        a = 0
        b = count - 1
        while a < b:
            m = (a + b + 1) // 2
            if row_starts[m] <= r:
                a = m
            else:
                b = m - 1
        local = r - row_starts[a]
        gx = table[a, 0]
        nx = table[a, 5]
        x0 = table[a, 2]
        y = local % table[a, 1] - table[a, 3]
        z = local // table[a, 1] - table[a, 4]
        at = starts[a] + local * gx
        if y >= 0 and y < table[a, 6] and z >= 0 and z < table[a, 7]:
            source = sources[a] + nx * (y + table[a, 6] * z) - x0
            for x in range(gx):
                if x >= x0 and x < x0 + nx:
                    marks[at + x] = own[source + x]
                else:
                    marks[at + x] = bit
        else:
            for x in range(gx):
                marks[at + x] = bit


@tack.kernel
def _set_bits(at, bit, marks):
    for i in range(at.shape[0]):
        marks[at[i]] = marks[at[i]] | bit


@tack.kernel
def _any_bit(marks, bit, found):
    for i in range(marks.shape[0]):
        if (tack.i32(marks[i]) & bit) != 0 and found[0] == 0:
            tack.atomic_max(found, 0, 1)


@tack.kernel
def _bit_flags(marks, bit, flags):
    for i in range(marks.shape[0]):
        flags[i] = 1.0 if (tack.i32(marks[i]) & bit) != 0 else 0.0


@tack.kernel
def _flagged_bits(flags, bit, marks):
    for i in range(marks.shape[0]):
        if flags[i] > 0.0:
            marks[i] = marks[i] | bit


def _extrapolated(grid, hidden, dims):
    """Positions of the points nothing filled, extrapolated linearly from their
    neighbours along each axis in turn, so a hidden ghost cell has a shape."""
    if not len(hidden):
        return grid
    shape = tuple(reversed(dims))
    known = np.ones(len(grid), bool)
    known[hidden] = False
    grid, known = grid.reshape((*shape, 3)).copy(), known.reshape(shape)
    for _ in range(2 * max(dims)):
        if known.all():
            break
        for axis in range(len(shape)):
            for step in (1, -1):
                near = np.roll(known, -step, axis)
                far = np.roll(known, -2 * step, axis)
                valid = ~known & near & far
                edge = [slice(None)] * len(shape)
                edge[axis] = slice(-2, None) if step == 1 else slice(None, 2)
                valid[tuple(edge)] = False
                if valid.any():
                    a = np.roll(grid, -step, axis)
                    b = np.roll(grid, -2 * step, axis)
                    grid[valid] = 2 * a[valid] - b[valid]
                    known |= valid
    return grid.reshape(-1, 3)


def amr_update_ghosts(amr, names):
    """``update_ghosts`` of a hierarchy ``ghost_cells`` made."""
    from tack.dataset.algorithms.ghost_cells import _kind

    if amr._fills is None:
        raise ValueError("update_ghosts needs the hierarchy ghost_cells made, which keeps "
                         "the exchanges")
    layout_boxes = [box for _, box in amr]
    values = {name: [] for name in names}

    def check():
        kinds = {}
        for name in names:
            for box in layout_boxes:
                field = box.fields[name]
                kinds[name] = _kind(field)
                if kinds[name] is None or not isinstance(field.values, tack.Array):
                    raise TypeError(f"update_ghosts refreshes point and cell fields of "
                                    f"explicit values; {name!r} is not one")
                values[name].append(field.values)
        return kinds

    # Every rank's boxes' say: a rank without boxes takes part in the others' fills,
    # and one whose boxes fail the check fails on every rank.
    every = agree(amr.world, check)
    for name in names:
        kinds = {k[name] for k in every if name in k}
        if len(kinds) > 1:
            raise TypeError(f"update_ghosts refreshes a field on one kind of entity; "
                            f"{name!r} is on {sorted(kinds)}")
        if kinds:
            amr._fills[kinds.pop()].run(values[name])


# -- fine onto coarse -----------------------------------------------------------------

def average_down(amr, field):
    """Puts the finer levels' data into the coarse cells and points they cover.

    It works in place, as AMReX's ``average_down``.

    Each refined coarse cell (``REFINEDCELL``) takes the volume-weighted
    average of the fine cells over it, each refined coarse point
    (``REFINEDPOINT``) the value of the fine point at its location; finest
    level first, so a value reaches the coarsest level in one call. An
    extensive field (``Field.kind.extent``: a mass, a count) is summed onto
    each refined coarse cell instead, integers too (a count stays exact).

    Parameters
    ----------
    amr : AMRDataSet
        The hierarchy.
    field : str
        A floating-point point or cell field every box has, or an extensive
        cell field of any type.

    Raises
    ------
    TypeError
        If ``amr`` is not an ``AMRDataSet``, the field is not a point or cell
        field of explicit floating-point arrays (or integers, if extensive),
        or the boxes disagree on whether it is extensive.
    ValueError
        If the field is an extensive point field: a coarse point taking the
        fine point's value there would lose the amounts of the fine points
        between, so give such a field as a density, or on cells. Or if a
        refinement ratio gives a coarse cell too many fine cells.
    """
    from tack.dataset.algorithms.ghost_cells import _kind

    if not isinstance(amr, AMRDataSet):
        raise TypeError(f"average_down takes an AMRDataSet, not {type(amr).__name__}")
    # The levels averaged onto, and the next finer ones.
    used = {k for level in range(amr.num_levels - 1)
            if len(amr._boxes[level + 1]) and len(amr._boxes[level]) for k in (level, level + 1)}

    def check():
        found, extents, integral = set(), set(), False
        for level, box in amr:
            found.add(_kind(box.fields[field]))
            given = box.fields[field].kind
            extents.add(given.extent if given is not None else None)
            array = box.fields[field].values
            if level not in used:
                continue
            scalar = getattr(array.dtype, "scalar_dtype", array.dtype)
            code = scalar.numpy_dtype.kind if isinstance(array, tack.Array) else None
            if code not in ("f", "i", "u"):
                raise TypeError(f"average_down averages floating-point values of explicit "
                                f"arrays; {field!r} is not one")
            integral = integral or code != "f"
        return found, extents, integral

    # Every rank's boxes' say: a rank without boxes knows nothing of the field, and
    # one whose boxes fail the check fails on every rank.
    said = agree(amr.world, check)
    kinds = set().union(*(found for found, _, _ in said))
    extents = set().union(*(given for _, given, _ in said))
    integral = any(integers for _, _, integers in said)
    if len(kinds) != 1 or None in kinds:
        raise TypeError(f"average_down averages a point or cell field; {field!r} is not one")
    kind = kinds.pop()
    if "extensive" in extents and len(extents) > 1:
        raise TypeError(f"average_down sums an extensive field and averages any other; "
                        f"{field!r} is extensive on some boxes and not on others")
    extensive = "extensive" in extents
    if extensive and kind == "points":
        raise ValueError(f"average_down does not coarsen an extensive point field, as "
                         f"{field!r} is: a coarse point takes the fine point's value there, "
                         f"losing the amounts of the fine points between; give it as a "
                         f"density, or on cells, where it is summed")
    if integral and not extensive:
        raise TypeError(f"average_down averages floating-point values, and sums integers "
                        f"only of an extensive cell field; {field!r} is integers and not "
                        f"extensive")
    how = "points" if kind == "points" else ("sum" if extensive else "average")
    dtype = next((box.fields[field].values.dtype for _, box in amr), None)
    for level in range(amr.num_levels - 2, -1, -1):
        if not len(amr._boxes[level + 1]) or not len(amr._boxes[level]):
            continue                         # nothing finer to average onto this level
        # Only this level's boxes and the next finer level's take part.
        groups = _Groups(amr, amr._extents, levels=(level, level + 1))
        values = [box.fields[field].values for box in groups.pieces]
        _average_level(amr, groups, level, how, values, dtype)


def _measures(box, device, dtype):
    """A box's cells' measures in ``dtype``: an image's, all alike, the product of its
    spacing (``cell_geometry`` of each of AMR-Wind's 15,598 boxes was 10 s)."""
    from tack.dataset.algorithms.cell_geometry import cell_geometry

    coordinates = box.geometry.values
    with device:
        if isinstance(coordinates, UniformCoordinates):
            d = len(box.topology.point_dims)
            volume = float(np.prod(np.asarray(coordinates._spacing, np.float64)[:d]))
            return tack.full((box.num_cells,), volume, dtype)
        return arrays.materialize(cell_geometry(box).measure.values)


# The averages are found from the boxes alone: each coarse box and each finer box
# over some of it are a pair, and each pair's covered coarse cells (points) a
# rectangle, so no table an entry per fine cell is made (the plan's D6). A row of a
# pair: the coarse box and the fine box (the levels' own ids); the coarse cells
# (points) of the coarse box the fine box covers, [lo, hi) ([lo, hi] for points);
# the entries staged for the pair where another group holds the fine box (fine
# cells, or coarse points), their first index and count along x and y, and where
# they start (-1 where nothing is staged); and the coarse box's pairs, [first, end).
_J, _S, _QLO, _QHI, _FLO, _FN, _AT, _FIRST, _END = (
    tack.constant(c) for c in (0, 1, 2, 5, 8, 11, 13, 14, 15))
_COLUMNS = 16


def _down_pairs(amr, level, how, onto=None):
    """Every box of ``level`` (those of the mask ``onto``) and box of ``level + 1`` over
    some of its cells (points), by coarse box then fine box, on the host and the same
    on every rank: ``(j, s, qlo, qhi, flo, fn)``, the pairs' boxes, covered coarse
    cells (points) and the entries a pair stages (`_COLUMNS`). For ``"first"`` the
    cells are those whose low corner's fine cell the fine box holds, ``[lo, hi]``
    as points are."""
    d = amr.dimension
    points = how in ("points", "first")
    r = _ratio3(amr, level)
    coarse = np.asarray(amr._boxes[level], np.int64).reshape(-1, 2, 3).copy()
    fine = np.asarray(amr._boxes[level + 1], np.int64).reshape(-1, 2, 3)
    if how == "first":      # the coarse cells whose first fine cell a fine box holds
        lo, hi = -(-fine[:, 0] // r), -(-fine[:, 1] // r) - 1
        coarse[:, 1] -= 1
    elif points:    # the coarse points a fine box holds: on its points, every r
        lo, hi = -(-fine[:, 0] // r), fine[:, 1] // r
    else:           # the coarse cells a fine box's cells are in
        lo, hi = fine[:, 0] // r, -(-fine[:, 1] // r)
    lo[:, d:], hi[:, d:] = 0, 0 if points else 1
    coarse[:, 0, d:], coarse[:, 1, d:] = 0, 0 if points else 1
    kept = np.flatnonzero(np.all(lo <= hi, axis=1))
    j = s = np.zeros(0, np.int64)
    if len(kept):
        with tack.device("cpu"):        # boxes are host metadata
            found = _box_pairs.pairs(coarse, np.stack([lo[kept], hi[kept]], axis=1), d,
                                     points)
            if found.count:
                j = found.first.numpy()[:found.count].astype(np.int64)
                s = kept[found.second.numpy()[:found.count]]
    if onto is not None:
        kept = onto[j]
        j, s = j[kept], s[kept]
    order = np.lexsort((s, j))
    j, s = j[order], s[order]
    qlo = np.maximum(coarse[j, 0], lo[s])
    qhi = np.minimum(coarse[j, 1], hi[s])
    if points:
        flo, fn = qlo, qhi - qlo + 1
    else:
        flo = np.maximum(fine[s, 0], qlo * r)
        fn = np.minimum(fine[s, 1], qhi * r) - flo
        flo[:, d:], fn[:, d:] = 0, 1
    return j, s, qlo, qhi, flo, fn


def _pair_rows(chosen, pairs, at):
    """The ``chosen`` pairs' rows (`_COLUMNS`), staging from ``at`` (-1 for none), and
    each one's coarse box's run of them."""
    j, s, qlo, qhi, flo, fn = (p[chosen] for p in pairs)
    n = len(j)
    rows = np.zeros((max(n, 1), _COLUMNS), np.int64)
    rows[:n, _J], rows[:n, _S] = j, s
    rows[:n, _QLO:_QLO + 3], rows[:n, _QHI:_QHI + 3] = qlo, qhi
    rows[:n, _FLO:_FLO + 3], rows[:n, _FN:_FN + 2] = flo, fn[:, :2]
    rows[:n, _AT] = at
    starts = np.flatnonzero(np.diff(j, prepend=-1)) if n else np.zeros(0, np.int64)
    ends = np.append(starts[1:], n)
    run = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, n)))
    rows[:n, _FIRST], rows[:n, _END] = starts[run], ends[run]
    return rows


def _staged_at(chosen, by, pairs):
    """Where each of the ``chosen`` pairs' staged entries start, ordered by ``by`` (the
    other group) then pair: the order the exchange delivers them in."""
    sizes = np.prod(pairs[5][chosen], axis=1)
    order = np.lexsort((chosen, by[chosen]))
    at = np.zeros(len(chosen), np.int64)
    at[order] = np.concatenate([[0], np.cumsum(sizes[order])[:-1]]) if len(chosen) else []
    return at, int(sizes.sum())


def _row_starts(rows, n, points):
    """Each pair's first row (along x) of covered coarse cells (points), and the
    total: a thread a row."""
    extra = 1 if points else 0
    span = rows[:n, _QHI + 1:_QHI + 3] - rows[:n, _QLO + 1:_QLO + 3] + extra
    return np.concatenate([[0], np.cumsum(np.prod(span, axis=1))]).astype(np.int64)


@tack.device_class
class _InOne:
    """A level's boxes of a group, their arrays one stretch: box ``j``'s entry ``at``
    is ``values[base[j] + at]``."""

    def __init__(self, values, base):
        self.values = values
        self.base = base

    @tack.func
    def get(self, j, at):
        return self.values[self.base[j] + at]

    @tack.func
    def put(self, j, at, value):
        self.values[self.base[j] + at] = value


@tack.device_class
class _InTable:
    """A level's boxes of a group, each its own array, read through an
    ``ArrayTable``: box ``j``'s is ``member[j]`` of the table."""

    def __init__(self, table, member):
        self.table = table
        self.member = member

    @tack.func
    def get(self, j, at):
        return self.table[self.member[j], at]


@tack.device_class
class _InBox:
    """One box's own array, written where a level's boxes are not one stretch: a
    launch a box."""

    def __init__(self, values):
        self.values = values

    @tack.func
    def put(self, j, at, value):
        self.values[at] = value


@tack.device_class
class _PerBox:
    """An image box's cells' measure, one a box."""

    def __init__(self, values):
        self.values = values

    @tack.func
    def get(self, j, at):
        return self.values[j]


@tack.func
def _same(x):
    return x


@tack.func
def _to_f32(x):
    return tack.f32(x)


@tack.func
def _to_f64(x):
    return tack.f64(x)


@tack.device_class
class _Average:
    """Cells averaged by measure: a fine cell gives its value times its measure and
    its measure, each in the value's type, as a sum of them over the coarse cell's
    fine cells is kept; the coarse cell takes the one over the other."""

    def __init__(self, measures, rounded):
        self.measures = measures
        self.rounded = rounded

    @tack.func
    def weigh(self, value, j, at):
        m = self.measures.get(j, at)
        return self.rounded(value * m), self.rounded(m)

    @tack.func
    def result(self, total, measure):
        return total / measure


@tack.device_class
class _Sum:
    """Cells summed (an extensive field): a fine cell gives its value."""

    @tack.func
    def weigh(self, value, j, at):
        return value, value

    @tack.func
    def result(self, total, measure):
        return total


@tack.func
def _fine_term(fine, how, values, staged, staged_measures, pairs, k, g, b, c, q0, q1, q2,
               r0, r1, r2):
    """Fine cell ``c`` (x fastest) of coarse cell ``q``, in fine box ``b``, weighed: read
    where it is where the group holds ``b``, else staged, by pair ``(j, b)``."""
    f0 = q0 * r0 + c % r0
    f1 = q1 * r1 + (c // r0) % r1
    f2 = q2 * r2 + c // (r0 * r1)
    term = staged[0]
    measure = staged_measures[0]
    if fine.group[b] == g:
        at = fine.at(b, f0, f1, f2, 0)
        term, measure = how.weigh(values.get(b, at), b, at)
    else:
        p = k
        if b != pairs[k, _S]:           # the coarse box's pair with box b
            p = pairs[k, _FIRST]
            while p < pairs[k, _END] - 1 and pairs[p, _S] != b:
                p += 1
        e = (pairs[p, _AT] + ((f2 - pairs[p, _FLO + 2]) * pairs[p, _FN + 1]
                              + (f1 - pairs[p, _FLO + 1])) * pairs[p, _FN]
             + (f0 - pairs[p, _FLO]))
        term = staged[e]
        measure = staged_measures[e]
    return term, measure


@tack.kernel
def _down_cells(coarse, fine, r0, r1, r2, pairs, row_starts, npairs, first_row, nrows, g,
                values, out, how, staged, staged_measures, marked, marks):
    # A thread a row (along x) of a pair's covered coarse cells. A cell whose lowest
    # fine box over it is the pair's takes its fine cells' sum (weighed, `how`), by
    # fine box, the lowest first, then x fastest, written at once; the cells other
    # pairs' boxes come first in are theirs. Fine values are read where they are,
    # or staged (another group's). With ``marked``, a cell the hierarchy does not
    # mark REFINEDCELL is left alone.
    for t in range(nrows):
        row = first_row + t
        k = _entry(row_starts, npairs, row)
        j = pairs[k, _J]
        s = pairs[k, _S]
        lo0 = pairs[k, _QLO]
        nx = pairs[k, _QHI] - lo0
        ny = pairs[k, _QHI + 1] - pairs[k, _QLO + 1]
        local = row - row_starts[k]
        q1 = pairs[k, _QLO + 1] + local % ny
        q2 = pairs[k, _QLO + 2] + local // ny
        boxes = tack.local_array(tack.i64, _MOST_FINE)
        found = tack.local_array(tack.i64, _MOST_FINE)
        # The fine box the last fine cell was in: a level's boxes do not overlap, so
        # the one holding a cell is the lowest, and the next cell is mostly in it too.
        last = s
        for i in range(nx):
            q0 = lo0 + i
            at = coarse.at(j, q0, q1, q2, 0)
            count = 0
            if marked == 0 or (tack.i32(marks.get(j, at)) & _REFINED) != 0:
                for k2 in range(r2):
                    for k1 in range(r1):
                        for k0 in range(r0):
                            f0 = q0 * r0 + k0
                            f1 = q1 * r1 + k1
                            f2 = q2 * r2 + k2
                            b = last
                            if fine.holds(b, f0, f1, f2, 0) == 0:
                                b = fine.find(f0, f1, f2, 0, -1, fine.big)
                            if b >= 0:
                                last = b
                                # After every child of a box at most b: by box, stable.
                                m = count
                                while m > 0 and boxes[m - 1] > b:
                                    boxes[m] = boxes[m - 1]
                                    found[m] = found[m - 1]
                                    m -= 1
                                boxes[m] = b
                                found[m] = (k2 * r1 + k1) * r0 + k0
                                count += 1
            if count > 0 and boxes[0] == s:
                total, measure = _fine_term(fine, how, values, staged, staged_measures,
                                            pairs, k, g, boxes[0], found[0], q0, q1, q2,
                                            r0, r1, r2)
                for m in range(1, count):
                    term, part = _fine_term(fine, how, values, staged, staged_measures,
                                            pairs, k, g, boxes[m], found[m], q0, q1, q2,
                                            r0, r1, r2)
                    total += term
                    measure += part
                out.put(j, at, how.result(total, measure))


@tack.kernel
def _down_points(coarse, fine, r0, r1, r2, pairs, row_starts, npairs, first_row, nrows, g,
                 values, out, staged, on):
    # A thread a row (along x) of a pair's covered coarse points: a point whose
    # lowest fine box holding it is the pair's takes the fine point's value there.
    # With ``on`` 0, coarse cells: each takes its low corner's fine cell's.
    for t in range(nrows):
        row = first_row + t
        k = _entry(row_starts, npairs, row)
        j = pairs[k, _J]
        s = pairs[k, _S]
        lo0 = pairs[k, _QLO]
        nx = pairs[k, _QHI] - lo0 + 1
        ny = pairs[k, _QHI + 1] - pairs[k, _QLO + 1] + 1
        local = row - row_starts[k]
        q1 = pairs[k, _QLO + 1] + local % ny
        q2 = pairs[k, _QLO + 2] + local // ny
        for i in range(nx):
            q0 = lo0 + i
            f0 = q0 * r0
            f1 = q1 * r1
            f2 = q2 * r2
            if fine.find(f0, f1, f2, on, -1, fine.big) == s:
                at = coarse.at(j, q0, q1, q2, on)
                if fine.group[s] == g:
                    out.put(j, at, values.get(s, fine.at(s, f0, f1, f2, on)))
                else:
                    out.put(j, at, staged[pairs[k, _AT] + local * nx + i])


@tack.kernel
def _stage_cells(fine, pairs, row_starts, npairs, nrows, values, how, out, out_measures):
    # A thread a row (along x) of a pair's fine cells another group averages onto:
    # each weighed, into the pair's stretch of ``out``.
    for row in range(nrows):
        k = _entry(row_starts, npairs, row)
        s = pairs[k, _S]
        nx = pairs[k, _FN]
        ny = pairs[k, _FN + 1]
        local = row - row_starts[k]
        f1 = pairs[k, _FLO + 1] + local % ny
        f2 = pairs[k, _FLO + 2] + local // ny
        first = pairs[k, _AT] + local * nx
        for i in range(nx):
            f0 = pairs[k, _FLO] + i
            at = fine.at(s, f0, f1, f2, 0)
            term, measure = how.weigh(values.get(s, at), s, at)
            out[first + i] = term
            out_measures[first + i] = measure


@tack.kernel
def _stage_points(fine, r0, r1, r2, pairs, row_starts, npairs, nrows, values, out, on):
    # A thread a row (along x) of a pair's coarse points another group takes: the
    # fine point's value at each (with ``on`` 0, coarse cells: `_down_points`).
    for row in range(nrows):
        k = _entry(row_starts, npairs, row)
        s = pairs[k, _S]
        nx = pairs[k, _FN]
        ny = pairs[k, _FN + 1]
        local = row - row_starts[k]
        q1 = pairs[k, _FLO + 1] + local % ny
        q2 = pairs[k, _FLO + 2] + local // ny
        first = pairs[k, _AT] + local * nx
        for i in range(nx):
            q0 = pairs[k, _FLO] + i
            out[first + i] = values.get(s, fine.at(s, q0 * r0, q1 * r1, q2 * r2, on))


def _boxes_of(parts, ids, count, device, dtype):
    """``parts`` (a level's boxes of a group, the level's ``ids``, of ``count``; of
    ``dtype``) read by box: one stretch where they are one (`_InOne`), else through a
    table of them (`_InTable`), else joined by a copy; and whether they are one
    stretch."""
    with device:
        if not parts:
            return _InOne(tack.zeros((1,), dtype), tack.zeros((1,), tack.i64)), False
        sizes = np.asarray([arrays.size_of(p) for p in parts], np.int64)
        base = np.full(max(count, 1), -1, np.int64)
        base[ids] = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        joined = arrays._joined_view(parts)
        if joined is not None:
            return _InOne(joined, tack.array(base, tack.i64)), True
        try:
            table = tack.ArrayTable(parts)
        except (TypeError, ValueError, NotImplementedError):
            return _InOne(tack.concat(parts), tack.array(base, tack.i64)), False
        member = np.full(max(count, 1), -1, np.int64)
        member[ids] = np.arange(len(parts))
        return _InTable(table, tack.array(member, tack.i64)), False


def _level_marks(groups, g, level, count, device):
    """The cell marks of group ``g``'s boxes of ``level`` read by box (`_boxes_of`), or
    None where a box of the group has none or lost them, whose cells are then all
    searched."""
    pieces = [groups.pieces[i] for i in groups.members[g]]
    if not pieces or any(p.ghosts is None or p._ghosts_lost for p in pieces):
        return None
    places, ids = groups.boxes(g, level)
    return _boxes_of([groups.pieces[i].ghosts.cells for i in places], ids, count, device,
                     tack.u8)[0]


def _weighing(how, groups, g, level, count, device, dtype):
    """How group ``g``'s fine cells (of ``level``) are weighed: `_Sum`, or `_Average` by
    their measures, an image box's one a box (`_PerBox`)."""
    if how == "sum":
        return _Sum()
    places, ids = groups.boxes(g, level)
    boxes = [groups.pieces[i] for i in places]
    scalar = getattr(dtype, "scalar_dtype", dtype)
    with device:
        if all(isinstance(b.geometry.values, UniformCoordinates) for b in boxes):
            volumes = np.zeros(max(count, 1), np.float64)
            for b, k in zip(boxes, ids):
                d = len(b.topology.point_dims)
                volumes[k] = np.prod(np.asarray(b.geometry.values._spacing, np.float64)[:d])
            measures = _PerBox(tack.array(volumes.astype(scalar.numpy_dtype), scalar))
            given = scalar
        else:
            parts = [_measures(b, device, scalar) for b in boxes]
            given = parts[0].dtype
            measures = _boxes_of(parts, ids, count, device, given)[0]
    rounded = (_same if given == scalar else
               {tack.f32: _to_f32, tack.f64: _to_f64}.get(scalar, _same))
    return _Average(measures, rounded)


def _average_level(amr, groups, level, how, values, dtype, onto=None):
    """``average_down``'s step onto ``level``, in place, onto its boxes of the mask
    ``onto`` (all by default), which finer boxes cover whole. ``how``: ``"average"``, ``"sum"``, ``"points"`` or
    ``"first"``, a coarse cell taking the value of the fine cell at its low corner. Each group's pairs of a box and a finer box over it
    (`_down_pairs`) are its coarse cells' (points') rows, a thread a row; the fine
    values other groups hold are staged by them first, the pairs' fine cells
    (points) alone, and sent."""
    blocks, extents, d = groups.blocks, amr._extents, amr.dimension
    points = how in ("points", "first")         # one fine value each, not a sum
    on = 1 if how == "points" else 0
    r = _ratio3(amr, level)
    if not points and int(np.prod(r[:d])) > int(_MOST_FINE):
        raise ValueError(f"average_down takes refinement ratios of at most {int(_MOST_FINE)} "
                         f"fine cells a coarse cell, not {tuple(r[:d])}")
    pairs = _down_pairs(amr, level, how, onto)
    of_coarse = groups.group[level][pairs[0]]
    of_fine = groups.group[level + 1][pairs[1]]
    crossing = bool((of_coarse != of_fine).any())
    ncoarse, nfine = len(amr._boxes[level]), len(amr._boxes[level + 1])
    scalar = getattr(dtype, "scalar_dtype", dtype)
    state, outgoing = {}, {}
    for g in blocks.local:
        device = blocks.device(g)
        table = _tables(amr, groups, extents, g)
        store = getattr(groups, "store", None)
        if store is not None:           # PROTOTYPE: a table's level, one stretch
            base = (groups.point_base if how == "points" else groups.cell_base)[level + 1]
            with device:
                fine_values = _InOne(values, tack.array(base, tack.i64))
                volume = float(np.prod(store.spacing[level + 1][:d]))
                weighing = None if points else _Sum() if how == "sum" else _Average(
                    _PerBox(tack.full((max(nfine, 1),), volume, scalar)), _same)
        else:
            places, ids = groups.boxes(g, level + 1)
            fine_values = _boxes_of([values[i] for i in places], ids, nfine, device, dtype)[0]
            weighing = None if points else _weighing(how, groups, g, level + 1, nfine, device,
                                                     dtype)
        state[g] = (table, fine_values, weighing)
        sent = np.flatnonzero((of_fine == g) & (of_coarse != g))
        if not len(sent):
            continue
        at, total = _staged_at(sent, of_coarse, pairs)
        rows = _pair_rows(sent, pairs, at)
        rows_of = np.prod(pairs[5][sent][:, 1:], axis=1)
        row_starts = np.concatenate([[0], np.cumsum(rows_of)]).astype(np.int64)
        with device:
            rows_d = tack.array(rows, tack.i64)
            starts_d = tack.array(row_starts, tack.i64)
            out = tack.empty((total,), dtype)
            measures = tack.empty((total,), scalar) if how == "average" else out
            fine = table(level + 1)
            if points:
                _stage_points(fine, *map(int, r), rows_d, starts_d, len(sent),
                              int(row_starts[-1]), fine_values, out, on)
            else:
                _stage_cells(fine, rows_d, starts_d, len(sent), int(row_starts[-1]),
                             fine_values, weighing, out, measures)
        ends = at + np.prod(pairs[5][sent], axis=1)
        outgoing[g] = {}
        for dest in np.unique(of_coarse[sent]):
            chosen = of_coarse[sent] == dest        # one stretch: by destination
            a, b = int(at[chosen].min()), int(ends[chosen].max())
            message = {"values": out[a:b]}
            if how == "average":
                message["measures"] = measures[a:b]
            outgoing[g][int(dest)] = message
    received = blocks.exchange(outgoing) if crossing else {}
    for g in blocks.local:
        mine = np.flatnonzero(of_coarse == g)
        if not len(mine):
            continue
        device = blocks.device(g)
        table, fine_values, weighing = state[g]
        staged_pairs = np.flatnonzero((of_coarse == g) & (of_fine != g))
        at = np.full(len(pairs[0]), -1, np.int64)
        at[staged_pairs] = _staged_at(staged_pairs, of_fine, pairs)[0]
        rows = _pair_rows(mine, pairs, at[mine])
        row_starts = _row_starts(rows, len(mine), points)
        store = getattr(groups, "store", None)
        coarse_places, coarse_ids = groups.boxes(g, level) if store is None else (None, None)
        with device:
            got = [received[g][source] for source in sorted(received.get(g, {}))]
            names = ("values", "measures") if how == "average" else ("values",)
            staged = {name: (tack.concat([m[name] for m in got]) if len(got) > 1 else
                             got[0][name] if got else
                             tack.zeros((1,), dtype if name == "values" else scalar))
                      for name in names}
            rows_d = tack.array(rows, tack.i64)
            starts_d = tack.array(row_starts, tack.i64)
            coarse = table(level)
            fine = table(level + 1)
            if store is not None:
                base = (groups.point_base if how == "points" else groups.cell_base)[level]
                out, joined = _InOne(values, tack.array(base, tack.i64)), True
            else:
                parts = [values[i] for i in coarse_places]
                out, joined = _boxes_of(parts, coarse_ids, ncoarse, device, dtype)
            if joined:
                launches = [(out, 0, int(row_starts[-1]))]
            else:           # a launch a coarse box, writing its own array
                first = np.flatnonzero(np.diff(rows[:len(mine), _J], prepend=-1))
                last = np.append(first[1:], len(mine))
                where = dict(zip(coarse_ids.tolist(), coarse_places))
                launches = [(_InBox(values[where[int(rows[a, _J])]]), int(row_starts[a]),
                             int(row_starts[b] - row_starts[a])) for a, b in zip(first, last)]
            if points:
                for writer, first_row, count in launches:
                    if count:
                        _down_points(coarse, fine, *map(int, r), rows_d, starts_d, len(mine),
                                     first_row, count, g, fine_values, writer,
                                     staged["values"], on)
                continue
            marks = None if onto is not None else _level_marks(groups, g, level, ncoarse, device)
            marked = (1, marks) if marks is not None else (
                0, _InOne(tack.zeros((1,), tack.u8), tack.zeros((1,), tack.i64)))
            for writer, first_row, count in launches:
                if count:
                    _down_cells(coarse, fine, *map(int, r), rows_d, starts_d, len(mine),
                                first_row, count, g, fine_values, writer, weighing,
                                staged["values"], staged.get("measures", staged["values"]),
                                *marked)
