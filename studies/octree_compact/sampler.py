# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A volume renderer on the compact forest: VolumeRenderer's march over a sampler that
finds each sample's leaf by the forest's ranks, with OctreeTents' "leaf" and "corners"
reconstructions, and macrocells whose ranges come from one bottom-up sweep (its
per-node ranges dropped once the macrocells have them)."""

import copy
from math import floor

import numpy as np

import tack
from tack.rendering._renderer import VolumeRenderer


@tack.device_class
class CompactSampler:
    def __init__(self, forest, corners, mode, codes=None, qlo=0.0, qstep=1.0):
        self.forest = forest
        self.corners = corners
        self.mode = mode                    # 0 leaf value, 1 corners, 2 corners as codes
        self.coarse = float(min(forest.sx, forest.sy, forest.sz))
        self.codes = codes if codes is not None else tack.zeros((8,), tack.u16)
        self.qlo = float(qlo)
        self.qstep = float(qstep)

    @tack.func
    def corner(self, c):
        """Corner value ``c`` (a node's eight from ``8 * n``), as f32 or decoded."""
        v = 0.0
        if self.mode == 2:
            v = self.qlo + tack.f32(tack.i32(self.codes[c])) * self.qstep
        else:
            v = self.corners[c]
        return v

    @tack.func
    def sample(self, p, first, stop, hint):
        n, depth, fx, fy, fz = self.forest.locate(p)
        size = self.coarse / tack.f32(1 << depth)
        value = 0.0
        valid = 0
        if n >= 0:
            if self.forest.is_hidden(n) == tack.u32(0):
                valid = 1
                if self.mode == 0:
                    value = self.forest.values[n]
                else:
                    c = n * 8
                    v00 = self.corner(c) * (1.0 - fx) + self.corner(c + 1) * fx
                    v10 = self.corner(c + 2) * (1.0 - fx) + self.corner(c + 3) * fx
                    v01 = self.corner(c + 4) * (1.0 - fx) + self.corner(c + 5) * fx
                    v11 = self.corner(c + 6) * (1.0 - fx) + self.corner(c + 7) * fx
                    value = (v00 * (1.0 - fy) + v10 * fy) * (1.0 - fz) + \
                        (v01 * (1.0 - fy) + v11 * fy) * fz
        return value, size, valid, hint


@tack.kernel
def _ranges_level(sampler, level, first, count, lows, highs):
    # One level's nodes, finest level first: a visible leaf its value (or its
    # corners') range, a refined node its children's, a hidden leaf none.
    for e in range(count):
        n = first + e
        lo = 3.0e38
        hi = -3.0e38
        if sampler.forest.is_refined(n) == tack.u32(1):
            c = sampler.forest.first_child(n, level)
            for o in range(8):
                lo = min(lo, lows[c + o])
                hi = max(hi, highs[c + o])
        elif sampler.forest.is_hidden(n) == tack.u32(0):
            if sampler.mode == 0:
                lo = sampler.forest.values[n]
                hi = lo
            else:
                for o in range(8):
                    lo = min(lo, sampler.corner(n * 8 + o))
                    hi = max(hi, sampler.corner(n * 8 + o))
        lows[n] = lo
        highs[n] = hi


@tack.kernel
def _encode(corners, lo, step, codes):
    # Each corner value as its nearest of 65,536 steps over the value range.
    for c in range(corners.shape[0]):
        q = floor((corners[c] - lo) / step + 0.5)
        codes[c] = tack.u16(min(max(int(q), 0), 65535))


@tack.kernel
def _macro(forest, depth, dx, dy, lows, highs, out_lo, out_hi):
    # Each macrocell (the nodes of level ``depth`` over the root grid) its node's range.
    for m in range(out_lo.shape[0]):
        x = m % dx
        y = (m // dx) % dy
        z = m // (dx * dy)
        root = (x >> depth) + forest.nx * ((y >> depth) + forest.ny * (z >> depth))
        mask = (1 << depth) - 1
        n = forest.node_down(root, x & mask, y & mask, z & mask, depth)
        lo = 3.0e38
        hi = -3.0e38
        if n >= 0:
            lo = lows[n]
            hi = highs[n]
        out_lo[m] = lo
        out_hi[m] = hi


class CompactRenderer(VolumeRenderer):
    """VolumeRenderer over the compact forest, macrocells as OctreeRenderer makes them
    (at most ``macrocells`` along the longest axis, at least a root cell)."""

    def __init__(self, forest, mode="leaf", corners=None, macrocells=64, value_range=None):
        local = copy.copy(forest)
        local.ox, local.oy, local.oz = 0.0, 0.0, 0.0
        if value_range is None:
            v = forest.values.numpy()
            visible = ~_bits(forest.refined, forest.num_nodes) & ~_bits(forest.hidden, forest.num_nodes)
            v = v[visible & np.isfinite(v)]
            value_range = (float(v.min()), float(v.max()))
        codes, qlo, qstep = None, 0.0, 1.0
        if mode == "coded":
            # Corner values are means of leaves' values: within the value range.
            qlo, qstep = value_range[0], max(value_range[1] - value_range[0], 1e-30) / 65535.0
            codes = tack.empty((len(corners),), tack.u16)
            _encode(corners, qlo, qstep, codes)
            corners = None
        if corners is None:
            corners = tack.zeros((8,), tack.f32)
        sampler = CompactSampler(local, corners, {"leaf": 0, "corners": 1, "coded": 2}[mode],
                                 codes, qlo, qstep)
        n = forest.num_nodes
        starts = forest.level_start.numpy()
        finest = forest.nlevels - 1
        nx, ny, nz = forest.nx, forest.ny, forest.nz
        depth = 0
        while max(nx, ny, nz) << (depth + 1) <= macrocells and depth < finest:
            depth += 1
        dims = (nx << depth, ny << depth, nz << depth)
        count = int(np.prod(dims))
        lows, highs = tack.empty((n,), tack.f32), tack.empty((n,), tack.f32)
        for level in range(finest, -1, -1):
            first, stop = int(starts[level]), int(starts[level + 1])
            _ranges_level(sampler, level, first, stop - first, lows, highs)
        macro_lo, macro_hi = tack.empty((count,), tack.f32), tack.empty((count,), tack.f32)
        _macro(local, depth, dims[0], dims[1], lows, highs, macro_lo, macro_hi)
        del lows, highs                         # the per-node ranges go
        corner = (forest.ox, forest.oy, forest.oz)
        side = (forest.sx, forest.sy, forest.sz)
        bounds = tuple(v for a in range(3) for v in (corner[a], corner[a] + side[a] * (nx, ny, nz)[a]))
        grid = {"origin": (0.0, 0.0, 0.0), "size": tuple(s / (1 << depth) for s in side), "dims": dims}
        VolumeRenderer.__init__(self, sampler, bounds, sampler.coarse / (1 << finest), grid,
                                macro_lo, macro_hi, None, None, value_range, forest.values.device,
                                corner, bounds)
        self.forest = forest


def _bits(words, n):
    """Bit ``k`` of the packed words for ``k < n``, as booleans."""
    w = words.numpy().astype(np.uint32)
    k = np.arange(n)
    return ((w[k >> 5] >> (k & 31).astype(np.uint32)) & 1).astype(bool)
