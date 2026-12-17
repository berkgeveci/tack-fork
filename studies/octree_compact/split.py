# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""bench.py's neighbour kernel by places, split: building the places top down, and the
gradient a level a launch (the level a scalar, no per-node level array)."""
import sys
import time

import numpy as np
from bench import _centre, _new_gradient, best, load, places_down

import tack


@tack.kernel
def gradient_level(forest, level, first, count, root, i, j, k, out):
    for e in range(count):
        n = first + e
        g = tack.vec3(0.0)
        if forest.is_refined(n) == tack.u32(0) and forest.is_hidden(n) == tack.u32(0):
            c, h = _centre(forest, level, tack.i64(root[n]), i[n], j[n], k[n])
            g = _new_gradient(forest, n, c, h)
        out[n] = g


octree, forest, tents, n = load()
ls = forest.level_start.numpy()
root, ii, jj, kk = (tack.empty((n,), tack.i32) for _ in range(4))
g = tack.empty((n,), tack.vec3(tack.f32))


def places():
    for lv in range(forest.nlevels):
        places_down(forest, lv, int(ls[lv]), int(ls[lv + 1] - ls[lv]), root, ii, jj, kk)


def gradient():
    for lv in range(forest.nlevels):
        gradient_level(forest, lv, int(ls[lv]), int(ls[lv + 1] - ls[lv]), root, ii, jj, kk, g)


t_p, _ = best(places)
t_g, _ = best(gradient)
print(f"split: places {t_p:.1f} ms, gradient a level a launch {t_g:.1f} ms, total {t_p + t_g:.1f} ms",
      flush=True)
