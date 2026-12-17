# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Why the compact neighbour gradient is slower on Metal: the six face lookups alone,
from centres made once (the same points for both layouts), in each layout's node order
and in the other's; and the full kernels launched once versus a level a launch."""
import sys

import numpy as np
from bench import best, load

import tack


@tack.kernel
def centres(tents, tree, level, key, values, out, half):
    # Today's layout: each node's centre and half side (a leaf; refined nodes get 0).
    from_key = 0
    for n in range(level.shape[0]):
        c = tack.vec3(0.0)
        h = tack.vec3(0.0)
        if values[n] > -1.0e38:
            lv = level[n]
            scale = 1.0 / tack.f32(1 << lv)
            i, j, m = _unkey(key[n], lv, 3)
            t = tree[n]
            c = tack.vec3(tents.ox + tents.sx * (tack.f32(t % tents.nx) + (tack.f32(i) + 0.5) * scale),
                          tents.oy + tents.sy * (tack.f32((t // tents.nx) % tents.ny) + (tack.f32(j) + 0.5) * scale),
                          tents.oz + tents.sz * (tack.f32(t // (tents.nx * tents.ny)) + (tack.f32(m) + 0.5) * scale))
            h = tack.vec3(0.5 * tents.sx * scale, 0.5 * tents.sy * scale, 0.5 * tents.sz * scale)
        out[n] = c
        half[n] = h


@tack.kernel
def six_old(tents, cs, hs, out):
    for n in range(cs.shape[0]):
        s = tack.i64(0)
        h = hs[n]
        if h[0] > 0.0:
            for a in range(3):
                e = tack.vec3(0.0)
                e[a] = 1.0
                u, d0, d1, d2, d3, d4, d5 = tents.leaf_at(cs[n] + e * (h * 1.5))
                d, d6, d7, d8, d9, d10, d11 = tents.leaf_at(cs[n] - e * (h * 1.5))
                s += u + d
        out[n] = s


@tack.kernel
def six_new(forest, cs, hs, out):
    for n in range(cs.shape[0]):
        s = tack.i64(0)
        h = hs[n]
        if h[0] > 0.0:
            for a in range(3):
                e = tack.vec3(0.0)
                e[a] = 1.0
                u, du = forest.leaf_at(cs[n] + e * (h * 1.5))
                d, dd = forest.leaf_at(cs[n] - e * (h * 1.5))
                s += u + d
        out[n] = s


from tack.dataset.octree import _unkey  # noqa: E402

octree, forest, tents, n = load()
c_old, h_old = tack.empty((n,), tack.vec3(tack.f32)), tack.empty((n,), tack.vec3(tack.f32))
centres(tents, octree.tree, octree.level, octree.key, tents.values, c_old, h_old)
order = forest.order
c_new = tack.array(c_old.numpy()[order], tack.vec3(tack.f32))
h_new = tack.array(h_old.numpy()[order], tack.vec3(tack.f32))
out = tack.empty((n,), tack.i64)
rows = {}
rows["today's layout, today's order"], _ = best(lambda: six_old(tents, c_old, h_old, out))
rows["compact layout, level order"], _ = best(lambda: six_new(forest, c_new, h_new, out))
rows["compact layout, today's order"], _ = best(lambda: six_new(forest, c_old, h_old, out))
rows["today's layout, level order"], _ = best(lambda: six_old(tents, c_new, h_new, out))
for k, v in rows.items():
    print(f"six lookups a leaf: {k}: {v:.1f} ms", flush=True)
