# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Cell values to points across box faces, within each level of an AMR hierarchy
(``docs/design/plans/amr-box-sets.md``, D7).

Box by box, a point on a face that boxes share is the mean of its own box's cells
around it, so sibling boxes disagree on their shared points and a contour has
hairline seams along box faces. Here a point's cells are found in its level's index
space: one in the point's own box is read there, one outside it in the sibling box of
the same level holding it, found by the level's bins of boxes (``amr._box_bins``).
Nothing is copied: a ghost layer (``ghost_cells(amr, 1)``) would copy every sibling's
cells around each box first.

- **Where every cell around a point is in its level**, the point's value is the ghost
  layer's projection, bit for bit: the cells are summed in the same order.
- **At a coarse-fine face** a point's cells beyond its level's boxes are not read (the
  ghost layer's would hold coarse values injected there): the mean of those there is.
  Between levels is AMR's own job (crack-free contours, #558).
- **Over MPI ranks**, a sibling on another rank is read through a halo: the part of it
  within a cell of this rank's boxes, received in one exchange a call (``_FaceHalo``,
  its layout made once and kept on the hierarchy). The result is one process's.

``face_means(amr, box_set, values)``: the box set's point values of its cell
``values``."""

import numpy as np

import tack
from tack import arrays
from tack import communication as tc

__all__ = ["face_means"]


def _global_layout(amr):
    """``(level_start, owner, local)``: each level's first global id (boxes numbered
    level by level, each level's rank by rank, as ``amr._boxes``), each global box's
    rank, and this rank's boxes' global ids in its own order (``for level, box in
    amr``), the box set's."""
    counts = amr.world._allgather([len(list(level)) for level in amr.levels])
    level_start, owner, local = [], [], []
    start = 0
    for level in range(amr.num_levels):
        level_start.append(start)
        for rank, part in enumerate(counts):
            owner.extend([rank] * part[level])
        local.extend(range(start + amr._first[level],
                           start + amr._first[level] + counts[amr.world.rank][level]))
        start += sum(part[level] for part in counts)
    return (np.asarray(level_start, np.int64), np.asarray(owner, np.int64),
            np.asarray(local, np.int64))


class _FaceHalo:
    """What a rank reads of other ranks' boxes, made once (collective) and kept on the
    hierarchy: for each box of another rank at the same level as one of this rank's
    that it meets when grown by a cell, the part of it within that cell (``win_lo``,
    ``win_hi``, in its level's cells) and where its cells start in the halo
    (``halo_start``, -1 for a box with none); and for each other rank, the rows of
    this rank's cells it sends, as ``(starts, counts)`` among this rank's box set's
    cells, x fastest."""

    def __init__(self, amr, every, cells, level_start, owner, local, cell_start, device):
        from tack.dataset._box_pairs import pairs

        world = amr.world
        me = world.rank
        d = amr.dimension
        n = len(owner)
        self.win_lo = every[:, 0].copy()
        self.win_hi = every[:, 0].copy()             # empty windows: nothing held
        self.halo_start = np.full(n, -1, np.int64)
        local_index = np.full(n, -1, np.int64)
        local_index[local] = np.arange(len(local))
        receive = []                                 # (source, box, lo, hi)
        self.sends = {}
        sends = {}
        live = np.arange(3) < d
        for level in range(amr.num_levels):
            lo = amr._boxes[level][:, 0]
            hi = amr._boxes[level][:, 1]
            if not len(lo):
                continue
            base = int(level_start[level])
            grow = np.where(live, 1, 0)
            with device:
                found = pairs(np.stack([lo - grow, hi + grow], axis=1), np.stack([lo, hi], axis=1),
                              d, closed=False, distinct=True)
            if not found.count:
                continue
            a = found.first.numpy().astype(np.int64) + base
            b = found.second.numpy().astype(np.int64) + base
            across = owner[a] != owner[b]
            a, b = a[across], b[across]
            part_lo = np.maximum(every[a, 0] - grow, every[b, 0])
            part_hi = np.minimum(every[a, 1] + grow, every[b, 1])
            for ai, bi, plo, phi in zip(a, b, part_lo, part_hi):
                key = (int(owner[ai]), int(bi))
                if key[0] == me:
                    receive.append((int(owner[bi]), int(bi), plo, phi))
                elif owner[bi] == me:
                    sends.setdefault(key, []).append((plo, phi))
        # A box's part for a rank: the box around its parts there.
        held = {}
        for source, box, plo, phi in receive:
            if box in held:
                held[box] = (source, np.minimum(held[box][1], plo), np.maximum(held[box][2], phi))
            else:
                held[box] = (source, plo, phi)
        start = 0
        self.receives = []
        for box in sorted(held, key=lambda g: (held[g][0], g)):
            source, plo, phi = held[box]
            self.win_lo[box], self.win_hi[box] = plo, phi
            self.halo_start[box] = start
            start += int(np.prod(np.maximum(phi - plo, 1)))
            self.receives.append((source, box))
        self.halo_cells = start
        for (rank, box), parts in sorted(sends.items()):
            plo = np.min([p[0] for p in parts], axis=0)
            phi = np.max([p[1] for p in parts], axis=0)
            rows = self.sends.setdefault(rank, ([], []))
            k = int(local_index[box])
            nx = int(cells[k][0])
            ny = int(cells[k][1])
            blo = every[box, 0]
            top = phi[2] if d == 3 else plo[2] + 1
            for z in range(int(plo[2]), int(top)):
                for y in range(int(plo[1]), int(phi[1])):
                    rows[0].append(int(cell_start[k]) + (int(plo[0]) - int(blo[0])) + nx * (
                        (y - int(blo[1])) + ny * (z - int(blo[2]))))
                    rows[1].append(int(phi[0] - plo[0]))
        self.sends = {r: (np.asarray(s, np.int64), np.asarray(c, np.int64))
                      for r, (s, c) in self.sends.items()}


@tack.kernel
def _gather_rows(src, starts, offsets, out):
    # Row r of ``src`` (from ``starts[r]``) to ``out`` at ``offsets[r]``.
    for r in range(starts.shape[0]):
        for i in range(offsets[r], offsets[r + 1]):
            out[i] = src[starts[r] + i - offsets[r]]


@tack.device_class
class _LevelCells:
    """Every rank's boxes level by level, for finding a cell index's box (``find``:
    the box of a level holding it, by the level's bins) and reading its value: in this
    rank's box set (``local``, the box's place there, or -1) or in the halo (the box's
    window ``win_lo``/``win_hi``, from ``halo_start``)."""

    def __init__(self, amr, every, level_of, level_start, local_of, cell_start, halo, device):
        from tack.dataset.amr import _box_bins

        d = amr.dimension
        origin, size, dims, start, offsets, ids = [], [], [], [], [], []
        for level in range(amr.num_levels):
            boxes = amr._boxes[level]
            lo, hi = amr.level_domain(level)
            if len(boxes):
                s, dm, off, idx = _box_bins(boxes, lo, hi, d)
            else:
                s, dm, off, idx = np.ones(3, np.int64), np.ones(3, np.int64), np.zeros(2, np.int64), np.zeros(0, np.int64)
            origin.append(np.asarray(lo, np.int64))
            size.append(s)
            dims.append(dm)
            start.append(sum(len(o) for o in offsets))
            offsets.append(np.asarray(off, np.int64) + sum(len(i) for i in ids))
            ids.append(np.asarray(idx, np.int64) + int(level_start[level]))

        def i64(parts):
            return tack.array(np.ascontiguousarray(np.concatenate(
                [np.ravel(np.asarray(p, np.int64)) for p in parts])), tack.i64)

        with device:
            self.box_lo = i64([every[:, 0]])
            self.box_hi = i64([every[:, 1]])
            self.origin, self.size, self.dims = i64(origin), i64(size), i64(dims)
            self.start, self.offsets, self.ids = i64([start]), i64(offsets), i64(ids)
            self.local = i64([local_of])
            self.cell_start = i64([cell_start])
            self.win_lo = i64([halo.win_lo])
            self.win_hi = i64([halo.win_hi])
            self.halo_start = i64([halo.halo_start])
            self.level_of = i64([level_of])

    @tack.func
    def holds(self, j, q0, q1, q2):
        return (q0 >= self.box_lo[3 * j] and q0 < self.box_hi[3 * j]
                and q1 >= self.box_lo[3 * j + 1] and q1 < self.box_hi[3 * j + 1]
                and q2 >= self.box_lo[3 * j + 2] and q2 < self.box_hi[3 * j + 2])

    @tack.func
    def find(self, level, q0, q1, q2):
        """The global id of the box of ``level`` holding cell ``q``, or -1."""
        found = tack.i64(-1)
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


@tack.device_class
class _FacePoints:
    """The points on the faces of a group of same-shaped boxes (``_GridPoints``
    ``grid``): those with a cell around them outside their box, ``count`` a box (a 3D
    box's first and last point layers whole, then each layer between its ring; a 2D
    box's ring), ``s`` running through the boxes one after another."""

    def __init__(self, grid):
        nx, ny, nz = grid.nx, grid.ny, grid.nz
        inner = max(nx - 2, 0) * max(ny - 2, 0) * (max(nz - 2, 0) if nz > 1 else 1)
        self.grid = grid
        self.count = nx * ny * nz - inner
        self.layer = nx * ny if nz > 1 else 0
        self.ring = 2 * nx + 2 * max(ny - 2, 0)
        self.first = 1 if nz > 1 else 0
        self.total = self.count * grid.grids.shape[0]

    @tack.func
    def point(self, s):
        """Face point ``s``'s box (its place in the group) and ``(i, j, k)``."""
        b = s // self.count
        r = s % self.count
        nx = self.grid.nx
        i = r - r
        j = r - r
        k = r - r
        if r < 2 * self.layer:
            k = 0 if r < self.layer else self.grid.nz - 1
            r = r % self.layer
            j = r // nx
            i = r % nx
        else:
            r = r - 2 * self.layer
            k = self.first + r // self.ring
            r = r % self.ring
            if r < 2 * nx:
                j = 0 if r < nx else self.grid.ny - 1
                i = r % nx
            else:
                r = r - 2 * nx
                j = 1 + r // 2
                i = 0 if r % 2 == 0 else nx - 1
        return b, i, j, k


@tack.kernel
def _means_across_faces(faces, cells, global_of, values, halo, out):
    # Each point on a box's faces the mean of the cells around it in its level, at
    # most 2^3, in increasing (k, j, i), as a ghost layer's projection sums them: in
    # its own box, else in the sibling holding the cell (the last one found first,
    # then the level's bins), on this rank or in the halo; a cell in no box of the
    # level is not read. The points inside a box were each box's own already.
    for s in range(faces.total):
        q, pi, pj, k = faces.point(s)
        b = faces.grid.grids[q]
        g = global_of[b]
        level = cells.level_of[g]
        total = values[faces.grid.cell_start[b]] * 0
        n = 0
        last = tack.i64(-1)
        for dk in range(2):
            for dj in range(2):
                for di in range(2):
                    ci = pi - 1 + di
                    cj = pj - 1 + dj
                    ck = k - 1 + dk
                    at = tack.i64(-1)
                    if ci >= 0 and ci < faces.grid.cx and cj >= 0 and cj < faces.grid.cy and ck >= 0 \
                            and ck < faces.grid.cz:
                        at = faces.grid.cell_start[b] + ci + faces.grid.cx * (cj + faces.grid.cy * ck)
                    elif faces.grid.nz > 1 or ck == 0:
                        q0 = cells.box_lo[3 * g] + ci
                        q1 = cells.box_lo[3 * g + 1] + cj
                        q2 = cells.box_lo[3 * g + 2] + ck
                        j = tack.i64(-1)
                        if last >= 0 and cells.holds(last, q0, q1, q2):
                            j = last
                        else:
                            j = cells.find(level, q0, q1, q2)
                        if j >= 0:
                            last = j
                            nx = cells.box_hi[3 * j] - cells.box_lo[3 * j]
                            ny = cells.box_hi[3 * j + 1] - cells.box_lo[3 * j + 1]
                            if cells.local[j] >= 0:
                                at = cells.cell_start[j] + (q0 - cells.box_lo[3 * j]) + nx * (
                                    (q1 - cells.box_lo[3 * j + 1])
                                    + ny * (q2 - cells.box_lo[3 * j + 2]))
                            elif cells.halo_start[j] >= 0:
                                w0 = cells.win_lo[3 * j]
                                w1 = cells.win_lo[3 * j + 1]
                                w2 = cells.win_lo[3 * j + 2]
                                wx = cells.win_hi[3 * j] - w0
                                wy = cells.win_hi[3 * j + 1] - w1
                                if (q0 >= w0 and q0 < cells.win_hi[3 * j] and q1 >= w1
                                        and q1 < cells.win_hi[3 * j + 1] and q2 >= w2
                                        and q2 < max(cells.win_hi[3 * j + 2], w2 + 1)):
                                    v = halo[cells.halo_start[j] + (q0 - w0) + wx * (
                                        (q1 - w1) + wy * (q2 - w2))]
                                    if n == 0:
                                        total = v
                                    else:
                                        total += v
                                    n += 1
                    if at >= 0:
                        v = values[at]
                        if n == 0:
                            total = v
                        else:
                            total += v
                        n += 1
        out[faces.grid.point_start[b] + pi + faces.grid.nx * (pj + faces.grid.ny * k)] = total / n


class _FaceTables:
    """``_LevelCells`` and ``_FaceHalo`` of a hierarchy and its box set's boxes, made
    once (collective) and kept on the hierarchy."""

    def __init__(self, amr, data):
        topology = data.topology
        device = data.device
        every = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])
        level_of = np.concatenate([np.full(len(amr._boxes[level]), level)
                                   for level in range(amr.num_levels)]).astype(np.int64)
        level_start, owner, local = _global_layout(amr)
        cells = topology.box_cells
        starts = topology.cell_start.numpy().astype(np.int64) if len(local) else np.zeros(0, np.int64)
        local_of = np.full(len(owner), -1, np.int64)
        local_of[local] = np.arange(len(local))
        cell_start = np.full(len(owner), -1, np.int64)
        cell_start[local] = starts
        self.halo = _FaceHalo(amr, every, cells, level_start, owner, local, starts, device)
        self.cells = _LevelCells(amr, every, level_of, level_start, local_of, cell_start,
                                 self.halo, device)
        with device:
            self.global_of = tack.array(local.astype(np.int64), tack.i64) if len(local) \
                else tack.zeros((1,), tack.i64)


def level_grids(data, level):
    """``data``'s ``point_grids`` (the whole box set's), each group's boxes those of
    ``level`` alone (all with ``level`` None), each point placed among the level's
    points (``point_start`` less the level's first; a level's boxes are one run of
    the whole's), and the number of the level's points: what ``project`` and
    ``gradients`` at points run to give one level."""
    topology = data.topology
    grids = topology.point_grids()
    if level is None:
        return grids, data.num_points
    levels = np.asarray(topology.box_levels, np.int64)
    mine = np.flatnonzero(levels == level)
    if not len(mine):
        return [], 0
    starts = topology.point_start.numpy().astype(np.int64)
    first = int(starts[mine[0]])
    count = int(starts[mine[-1] + 1] - first) if mine[-1] + 1 < len(starts) \
        else data.num_points - first
    out = []
    with data.device:
        shifted = tack.array(starts - first, tack.i64)
        for cx, cy, cz, nx, ny, nz, boxes, cell_start, _ in grids:
            members = boxes.numpy()
            members = members[levels[members] == level]
            if len(members):
                out.append((cx, cy, cz, nx, ny, nz,
                            tack.array(members.astype(boxes.dtype.numpy_dtype), boxes.dtype),
                            cell_start, shifted))
    return out, count


def face_means(amr, data, values, level=None):
    """The box set ``data``'s (of the whole hierarchy ``amr``) point values of its cell
    ``values``, across box faces within each level (the module's docstring); with
    ``level``, that level's points alone, only its boxes' points computed (the
    values read are the whole's). Collective over the hierarchy's ranks (the halo's
    exchange)."""
    from tack.dataset.algorithms.project import _cell_means_at_points, _GridPoints

    tables = amr.__dict__.get("_face_tables")
    if tables is None:
        tables = amr._face_tables = _FaceTables(amr, data)
    halo = tables.halo
    world = amr.world
    me = world.rank
    device = data.device
    values = arrays.materialize(values)
    width = arrays.width_of(values)
    element = tack.vec(width, arrays.dtype_of(values)) if width else arrays.dtype_of(values)
    outgoing = {me: {}}
    with device:
        for rank, (starts, counts) in halo.sends.items():
            offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
            part = tack.empty((int(offsets[-1]),), element)
            if len(starts):
                _gather_rows(values, tack.array(starts, tack.i64), tack.array(offsets, tack.i64),
                             part)
            outgoing[me][rank] = {"values": part}
    received = tc.Blocks([device], world).exchange(outgoing)[me] if world.size > 1 else {}
    with device:
        sources = sorted({source for source, _ in halo.receives})
        parts = [received[s]["values"] for s in sources]
        halo_values = (arrays._joined(parts) if len(parts) > 1 else parts[0]) if parts \
            else tack.zeros((1,), element)
        grids, count = level_grids(data, level)
        out = tack.empty((count,), element)
        if count:
            # Every point its own box's mean, then the points on box faces across
            # them: the GPU's threads inside boxes need not wait on those that look
            # boxes up (AMR-Wind on Metal: 1.8 s in one pass, 0.48 s in two).
            for grid in grids:
                points = _GridPoints(*grid)
                _cell_means_at_points(points, values, out)
                faces = _FacePoints(points)
                if faces.total:
                    _means_across_faces(faces, tables.cells, tables.global_of, values,
                                        halo_values, out)
    return out
