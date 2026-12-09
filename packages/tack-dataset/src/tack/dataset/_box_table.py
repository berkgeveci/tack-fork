# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An AMR hierarchy's boxes as one table on a device, for AMR's own algorithms
(``docs/design/plans/amr-box-sets.md``, D8): every rank's boxes level by level, in the
hierarchy's order (``amr._boxes``), each box's cell-index box ``[lo, hi)`` and level,
and each level's bins of boxes (``amr._box_bins``, over ``amr.level_domain``), which
find the box of a level holding a cell or point index.

``box_table(amr, device)`` makes it once a device and keeps it on the hierarchy. The
algorithms that look boxes up -- projection across box faces (``_amr_faces``) and the
ghost fills (``amr_ghosts``, through a level's view) -- read it rather than building
their own. A box is named by its global id, its place in the table; a level's boxes
are ``level_start[level]`` on, ``level_start[level + 1]`` excluded."""

import numpy as np

import tack

__all__ = ["BoxTable", "box_table"]


@tack.device_class
class BoxTable:
    """The table (the module's docstring): ``lo``, ``hi`` (three a box), ``level`` (a
    box's), ``level_start`` (each level's first box, and the count after the last);
    per level its bins' ``origin``, ``size`` and ``dims`` (three a level),
    ``bin_start`` (its first bin), and bin ``b``'s boxes ``ids[offsets[b]:offsets[b +
    1]]``, global ids in increasing order; ``d`` the hierarchy's dimension and
    ``count`` its boxes."""

    def __init__(self, amr, device):
        from tack.dataset.amr import _box_bins

        d = amr.dimension
        lo, hi, level_of, level_start = [], [], [], [0]
        origin, size, dims, bin_start, offsets, ids = [], [], [], [], [], []
        bins = 0
        for level in range(amr.num_levels):
            boxes = np.asarray(amr._boxes[level], np.int64).reshape(-1, 2, 3)
            domain_lo, domain_hi = amr.level_domain(level)
            s, dm, off, idx = _box_bins(boxes, np.asarray(domain_lo, np.int64),
                                        np.asarray(domain_hi, np.int64), d)
            lo.append(boxes[:, 0])
            hi.append(boxes[:, 1])
            level_of.append(np.full(len(boxes), level, np.int64))
            origin.append(np.asarray(domain_lo, np.int64))
            size.append(s)
            dims.append(dm)
            bin_start.append(bins)
            offsets.append(np.asarray(off, np.int64) + sum(len(i) for i in ids))
            ids.append(np.asarray(idx, np.int64) + level_start[-1])
            bins += len(off)
            level_start.append(level_start[-1] + len(boxes))

        def i64(parts):
            flat = np.concatenate([np.ravel(np.asarray(p, np.int64)) for p in parts]) \
                if parts else np.zeros(0, np.int64)
            if not len(flat):
                flat = np.zeros(1, np.int64)        # an array a kernel can take
            return tack.array(np.ascontiguousarray(flat), tack.i64)

        with device:
            self.lo, self.hi, self.level = i64(lo), i64(hi), i64(level_of)
            self.level_start = i64([level_start])
            self.origin, self.size, self.dims = i64(origin), i64(size), i64(dims)
            self.bin_start, self.offsets, self.ids = i64([bin_start]), i64(offsets), i64(ids)
        self.d = int(d)
        self.count = int(level_start[-1])
        self.starts = np.asarray(level_start, np.int64)      # on the host

    @tack.func
    def holds(self, j, q0, q1, q2, closed):
        """Whether box ``j`` holds index ``q``: ``[lo, hi)``, or ``[lo, hi]`` closed."""
        inside = 1
        for a in range(self.d):
            q = q0 if a == 0 else (q1 if a == 1 else q2)
            low = self.lo[3 * j + a]
            high = self.hi[3 * j + a]
            if q < low or q > high or (closed == 0 and q == high):
                inside = 0
        return inside

    @tack.func
    def bin_of(self, level, q0, q1, q2):
        """The table's bin of ``level`` holding index ``q``, or -1 outside its bins."""
        r = 3 * level
        b0 = (q0 - self.origin[r]) // self.size[r]
        b1 = (q1 - self.origin[r + 1]) // self.size[r + 1] if self.d > 1 else 0 * q1
        b2 = (q2 - self.origin[r + 2]) // self.size[r + 2] if self.d > 2 else 0 * q2
        b = -1 + 0 * q0
        if (b0 >= 0 and b1 >= 0 and b2 >= 0 and b0 < self.dims[r] and b1 < self.dims[r + 1]
                and b2 < self.dims[r + 2]):
            b = self.bin_start[level] + b0 + self.dims[r] * (b1 + self.dims[r + 1] * b2)
        return b

    @tack.func
    def find(self, level, q0, q1, q2, closed, skip, below):
        """The lowest box of ``level`` below ``below``, other than ``skip`` (global
        ids), that holds index ``q`` (``[lo, hi)``, or ``[lo, hi]`` closed), or -1."""
        found = -1 + 0 * q0
        b = self.bin_of(level, q0, q1, q2)
        if b >= 0:
            m = self.offsets[b]
            while m < self.offsets[b + 1] and found < 0:
                j = self.ids[m]
                if j != skip and j < below and self.holds(j, q0, q1, q2, closed) == 1:
                    found = j
                m += 1
        return found

    @tack.func
    def find_scaled(self, level, q0, q1, q2, r0, r1, r2):
        """The lowest box of ``level`` that holds ``q / r`` (a finer level's index,
        ``r`` the ratio), closed, or -1."""
        found = -1 + 0 * q0
        b = self.bin_of(level, q0 // r0, q1 // r1, q2 // r2)
        if b >= 0:
            m = self.offsets[b]
            while m < self.offsets[b + 1] and found < 0:
                j = self.ids[m]
                inside = 1
                for a in range(self.d):
                    q = q0 if a == 0 else (q1 if a == 1 else q2)
                    r = r0 if a == 0 else (r1 if a == 1 else r2)
                    if q < self.lo[3 * j + a] * r or q > self.hi[3 * j + a] * r:
                        inside = 0
                if inside == 1:
                    found = j
                m += 1
        return found

    @tack.func
    def row_boxes(self, level, q1, q2, x0, x1, closed, skip, most, found):
        """The boxes of ``level`` other than ``skip`` that hold ``(q1, q2)`` along y and
        z (``[lo, hi)``, or ``[lo, hi]`` closed) and meet ``[x0, x1]`` along x, in
        ``found`` in increasing order, from the bins the row crosses: their number,
        or -1 where there are more than ``most`` (at most ``found``'s size)."""
        count = 0 * q1
        r = 3 * level
        b1 = (q1 - self.origin[r + 1]) // self.size[r + 1] if self.d > 1 else 0 * q1
        b2 = (q2 - self.origin[r + 2]) // self.size[r + 2] if self.d > 2 else 0 * q2
        first = max((x0 - self.origin[r]) // self.size[r], 0)
        last = min((x1 - self.origin[r]) // self.size[r], self.dims[r] - 1)
        if b1 >= 0 and b2 >= 0 and b1 < self.dims[r + 1] and b2 < self.dims[r + 2]:
            for b0 in range(first, last + 1):
                b = self.bin_start[level] + b0 + self.dims[r] * (b1 + self.dims[r + 1] * b2)
                for m in range(self.offsets[b], self.offsets[b + 1]):
                    j = self.ids[m]
                    meets = 1 if j != skip and count >= 0 else 0
                    if meets == 1 and (self.lo[3 * j] > x1 or self.hi[3 * j] < x0
                                       or (closed == 0 and self.hi[3 * j] == x0)):
                        meets = 0
                    for a in range(1, self.d):
                        q = q1 if a == 1 else q2
                        if meets == 1 and (q < self.lo[3 * j + a] or q > self.hi[3 * j + a]
                                           or (closed == 0 and q == self.hi[3 * j + a])):
                            meets = 0
                    at = count
                    if meets == 1:
                        # In order, once: a box is in every bin it reaches.
                        while at > 0 and found[at - 1] > j:
                            at -= 1
                        if at > 0 and found[at - 1] == j:
                            meets = 0
                    if meets == 1:
                        if count == most:
                            count = -1
                        else:
                            k = count
                            while k > at:
                                found[k] = found[k - 1]
                                k -= 1
                            found[at] = j
                            count += 1
        return count


def box_table(amr, device):
    """The hierarchy's ``BoxTable`` on ``device``, made on first use (collective only
    in that it reads the gathered boxes every rank holds alike) and kept on it."""
    tables = amr.__dict__.setdefault("_box_tables", {})
    if device not in tables:
        tables[device] = BoxTable(amr, device)
    return tables[device]
