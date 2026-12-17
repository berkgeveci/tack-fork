# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A compact octree for a study (32-bit node numbers: up to 2^31 nodes): VTK's implicit trees, laid out for parallel kernels.

The forest's nodes are stored level by level: every tree's root, then every node of
level 1, and so on; within a level by tree, then by key, so the children of a refined
node are 8 consecutive nodes, in the order of their parents. A node is then its index
alone. What is stored:

- ``refined``: one bit a node (u32 words);
- ``rank``: per word, the refined nodes before it (u32): a node's refined
  predecessors are one read and one popcount;
- ``hidden``: one bit a node;
- ``level_start`` and ``level_rank``: per level, its first node and the refined
  nodes before it (a few entries);
- ``roots``: each root cell's node (-1 where none), and ``root_cell``, each root
  node's cell;
- the field, one value a node, in this order.

A refined node ``n`` of level ``L`` has its first child at
``level_start[L + 1] + 8 * (rank(n) - level_rank[L])``. Finding a point is a walk
down from its root, a rank a level. A node's parent is the reverse: the
``(n - level_start[L]) // 8``-th refined node of level ``L - 1``, found by a binary
search of the ranks and a select in one word.
"""

from math import floor

import numpy as np

import tack
from tack.dataset.ghosts import Ghosts
from tack.dataset.octree import _root_cells


@tack.func
def popcount(x):
    v = tack.u32(x)
    v = v - ((v >> tack.u32(1)) & tack.u32(0x55555555))
    v = (v & tack.u32(0x33333333)) + ((v >> tack.u32(2)) & tack.u32(0x33333333))
    v = (v + (v >> tack.u32(4))) & tack.u32(0x0F0F0F0F)
    return tack.i32((v * tack.u32(0x01010101)) >> tack.u32(24))


@tack.device_class
class CompactForest:
    """The arrays above, with ``leaf_at``, ``first_child``, ``parent`` and ``cell_of``
    for kernels. Root cells are all one size (as ``OctreeTents`` needs)."""

    def __init__(self, octree, field):
        tree, level, key = octree._tree, np.asarray(octree._level), octree._key
        marks = octree.marks.numpy()
        order = np.lexsort((key, tree, level))
        n = len(order)
        lv = level[order]
        finest = int(lv.max()) if n else 0
        counts = np.bincount(lv, minlength=finest + 2)
        level_start = np.zeros(finest + 3, np.int64)
        level_start[1:] = np.cumsum(counts)
        refined = (marks[order] & Ghosts.REFINEDCELL) != 0
        hidden = (marks[order] & Ghosts.HIDDENCELL) != 0
        words = (n + 31) // 32
        bits_r = np.zeros(words * 32, bool)
        bits_r[:n] = refined
        bits_h = np.zeros(words * 32, bool)
        bits_h[:n] = hidden
        packed_r = np.packbits(bits_r.reshape(-1, 32)[:, ::-1], axis=1).view(">u4").reshape(-1)
        packed_h = np.packbits(bits_h.reshape(-1, 32)[:, ::-1], axis=1).view(">u4").reshape(-1)
        per_word = np.add.reduceat(bits_r, np.arange(0, words * 32, 32)) if words else np.zeros(0)
        rank = np.zeros(words + 1, np.int64)
        rank[1:] = np.cumsum(per_word)
        cum = np.concatenate([[0], np.cumsum(refined)])
        level_rank = cum[np.minimum(level_start, n)]
        lo, sizes = _root_cells(octree.roots)
        nx, ny, nz = (int(m) - 1 for m in octree.roots.topology.point_dims)
        roots = np.full(nx * ny * nz, -1, np.int32)
        root_cell = tree[order[: counts[0]]].astype(np.int32)
        roots[root_cell] = np.arange(counts[0], dtype=np.int32)
        origin = np.asarray(octree.origin, np.float64)
        with octree.device:
            self.refined = tack.array(packed_r.astype(np.uint32), tack.u32)
            self.hidden = tack.array(packed_h.astype(np.uint32), tack.u32)
            self.rank = tack.array(rank.astype(np.uint32), tack.u32)
            self.level_start = tack.array(level_start.astype(np.int32), tack.i32)
            self.level_rank = tack.array(level_rank.astype(np.int32), tack.i32)
            self.roots = tack.array(roots, tack.i32)
            self.root_cell = tack.array(root_cell, tack.i32)
            self.values = tack.array(np.asarray(octree._field(field).numpy())[order]
                                     .astype(np.float32), tack.f32)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.ox, self.oy, self.oz = (float(lo[0, a] + origin[a]) for a in range(3))
        self.sx, self.sy, self.sz = (float(s) for s in sizes[0])
        self.nlevels = finest + 1
        self.words = int(words)
        #: For checks: the compact index of each of the octree's nodes.
        self.order = order
        self.num_nodes = n

    def nbytes(self):
        return sum(a.nbytes for a in (self.refined, self.hidden, self.rank, self.level_start,
                                      self.level_rank, self.roots, self.root_cell))

    @tack.func
    def is_refined(self, n):
        return (self.refined[n >> 5] >> tack.u32(n & 31)) & tack.u32(1)

    @tack.func
    def is_hidden(self, n):
        return (self.hidden[n >> 5] >> tack.u32(n & 31)) & tack.u32(1)

    @tack.func
    def rank_of(self, n):
        w = n >> 5
        below = (tack.u32(1) << tack.u32(n & 31)) - tack.u32(1)
        return tack.i32(self.rank[w]) + popcount(self.refined[w] & below)

    @tack.func
    def first_child(self, n, level):
        return self.level_start[level + 1] + 8 * (self.rank_of(n) - self.level_rank[level])

    @tack.func
    def level_of(self, n):
        level = 0
        for b in range(self.nlevels):
            if self.level_start[b] <= n:
                level = b
        return level

    @tack.func
    def parent(self, n, level):
        """The parent of node ``n`` of ``level`` (> 0)."""
        r = self.level_rank[level - 1] + ((n - self.level_start[level]) >> 3)
        # The word holding the r-th refined node: the last word whose rank is <= r.
        lo = self.level_start[level - 1] >> 5
        hi = (self.level_start[level] - 1) >> 5
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if tack.i32(self.rank[mid]) <= r:
                lo = mid
            else:
                hi = mid - 1
        word = self.refined[lo]
        left = r - tack.i32(self.rank[lo])
        bit = 0
        for b in range(32):
            if ((word >> tack.u32(b)) & tack.u32(1)) == tack.u32(1):
                if left == 0:
                    bit = b
                left -= 1
        return lo * 32 + bit

    @tack.func
    def cell_of(self, n):
        """Node ``n``'s level, root cell and integer coordinates within its root."""
        level = self.level_of(n)
        i = tack.i32(0)
        j = tack.i32(0)
        k = tack.i32(0)
        m = n
        for step in range(level):
            here = level - step
            o = (m - self.level_start[here]) & 7
            i = i | ((o & 1) << step)
            j = j | (((o >> 1) & 1) << step)
            k = k | (((o >> 2) & 1) << step)
            m = self.parent(m, here)
        return level, self.root_cell[m], i, j, k

    @tack.func
    def locate(self, p):
        """The leaf holding ``p`` (-1 where no tree is), as ``OctreeTents.leaf_at``
        finds it, its level, and ``p``'s place in it, 0 to 1 along each axis."""
        rx = (p[0] - self.ox) / self.sx
        ry = (p[1] - self.oy) / self.sy
        rz = (p[2] - self.oz) / self.sz
        ti = min(max(int(floor(rx)), 0), self.nx - 1)
        tj = min(max(int(floor(ry)), 0), self.ny - 1)
        tk = min(max(int(floor(rz)), 0), self.nz - 1)
        fx = min(max(rx - tack.f32(ti), 0.0), 0.999999)
        fy = min(max(ry - tack.f32(tj), 0.0), 0.999999)
        fz = min(max(rz - tack.f32(tk), 0.0), 0.999999)
        n = self.roots[ti + self.nx * (tj + self.ny * tk)]
        depth = 0
        while n >= 0 and self.is_refined(n) == tack.u32(1):
            jx = 1 if fx >= 0.5 else 0
            jy = 1 if fy >= 0.5 else 0
            jz = 1 if fz >= 0.5 else 0
            fx = 2.0 * fx - tack.f32(jx)
            fy = 2.0 * fy - tack.f32(jy)
            fz = 2.0 * fz - tack.f32(jz)
            n = self.first_child(n, depth) + jx + 2 * jy + 4 * jz
            depth += 1
        return n, depth, fx, fy, fz

    @tack.func
    def leaf_at(self, p):
        """The leaf holding ``p`` (-1 where no tree is) and its level."""
        n, depth, fx, fy, fz = self.locate(p)
        return n, depth

    @tack.func
    def node_down(self, root, i, j, k, depth):
        """The node of level ``depth`` at integer place ``(i, j, k)`` in root cell
        ``root``, or the leaf above it holding it (-1 where no tree is)."""
        n = self.roots[root]
        level = 0
        while level < depth and n >= 0 and self.is_refined(n) == tack.u32(1):
            b = depth - 1 - level
            o = ((i >> b) & 1) + 2 * ((j >> b) & 1) + 4 * ((k >> b) & 1)
            n = self.first_child(n, level) + o
            level += 1
        return n

    @tack.func
    def node_at(self, level, i, j, k):
        """The node of ``level`` at that level's lattice cell ``(i, j, k)`` (over the
        whole root grid), or -1 where a coarser leaf holds the cell or no tree is: as
        ``OctreeTents.node_at``."""
        n = tack.i32(-1)
        ti = i >> level
        tj = j >> level
        tk = k >> level
        if i >= 0 and j >= 0 and k >= 0 and ti < self.nx and tj < self.ny and tk < self.nz:
            n = self.roots[ti + self.nx * (tj + self.ny * tk)]
            d = level
            here = 0
            while n >= 0 and d > 0:
                if self.is_refined(n) == tack.u32(0):
                    n = tack.i32(-1)
                else:
                    d -= 1
                    n = self.first_child(n, here) + ((i >> d) & 1) + 2 * ((j >> d) & 1) + \
                        4 * ((k >> d) & 1)
                    here += 1
        return n
