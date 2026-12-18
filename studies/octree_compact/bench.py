# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The compact forest against OctreeDataSet on Deep Water Impact step 15159 (93.6M
nodes): memory, leaf lookup, a level sweep (average_up) and a neighbour-heavy kernel
(each leaf's gradient by central differences across its six faces).
Usage: bench.py DEVICE"""

import os
import json
import resource
import sys
import time

import numpy as np
from compact import CompactForest

import tack
import tack.dataset as td
from tack.dataset.octree import _unkey
from tack.rendering._octree import OctreeTents

S = os.environ.get("OCTREE_BENCH", os.path.expanduser("~/octree-bench"))
device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
tack.set_default_device(device)
GB = 2.0 ** 30
results = {"device": device}


def best(f, runs=3):
    f()
    tack.sync()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        out = f()
        tack.sync()
        times.append(1000 * (time.perf_counter() - t))
    return min(times), out


# -- the kernels, alike for both layouts --------------------------------------------


@tack.kernel
def find_old(tents, points, out):
    for i in range(points.shape[0]):
        n, size, depth, inside, fx, fy, fz = tents.leaf_at(points[i])
        out[i] = n


@tack.kernel
def find_new(forest, points, out):
    for i in range(points.shape[0]):
        n, depth = forest.leaf_at(points[i])
        out[i] = n


@tack.func
def _value(sampler_values, n, own):
    v = own
    if n >= 0:
        u = sampler_values[n]
        if u > -1.0e38:
            v = u
    return v


@tack.kernel
def gradient_old(tents, tree, level, key, out):
    # Each leaf's centre from its key; its face neighbours' values by leaf_at.
    for n in range(level.shape[0]):
        own = tents.values[n]
        g = tack.vec3(0.0)
        if own > -1.0e38:
            lv = level[n]
            i, j, m = _unkey(key[n], lv, 3)
            t = tree[n]
            ti = t % tents.nx
            tj = (t // tents.nx) % tents.ny
            tk = t // (tents.nx * tents.ny)
            scale = 1.0 / tack.f32(1 << lv)
            hx = 0.5 * tents.sx * scale
            hy = 0.5 * tents.sy * scale
            hz = 0.5 * tents.sz * scale
            c = tack.vec3(tents.ox + tents.sx * (tack.f32(ti) + (tack.f32(i) + 0.5) * scale),
                          tents.oy + tents.sy * (tack.f32(tj) + (tack.f32(j) + 0.5) * scale),
                          tents.oz + tents.sz * (tack.f32(tk) + (tack.f32(m) + 0.5) * scale))
            h = tack.vec3(hx, hy, hz)
            for a in range(3):
                e = tack.vec3(0.0)
                e[a] = 1.0
                up, d0, d1, d2, d3, d4, d5 = tents.leaf_at(c + e * (h * 1.5))
                down, d6, d7, d8, d9, d10, d11 = tents.leaf_at(c - e * (h * 1.5))
                g[a] = (_value(tents.values, up, own) - _value(tents.values, down, own)) / (4.0 * h[a])
        out[n] = g


@tack.func
def _centre(forest, lv, t, i, j, m):
    ti = t % forest.nx
    tj = (t // forest.nx) % forest.ny
    tk = t // (forest.nx * forest.ny)
    scale = 1.0 / tack.f32(1 << lv)
    c = tack.vec3(forest.ox + forest.sx * (tack.f32(ti) + (tack.f32(i) + 0.5) * scale),
                  forest.oy + forest.sy * (tack.f32(tj) + (tack.f32(j) + 0.5) * scale),
                  forest.oz + forest.sz * (tack.f32(tk) + (tack.f32(m) + 0.5) * scale))
    h = tack.vec3(0.5 * forest.sx * scale, 0.5 * forest.sy * scale, 0.5 * forest.sz * scale)
    return c, h


@tack.func
def _new_gradient(forest, n, c, h):
    own = forest.values[n]
    g = tack.vec3(0.0)
    for a in range(3):
        e = tack.vec3(0.0)
        e[a] = 1.0
        up, d0 = forest.leaf_at(c + e * (h * 1.5))
        down, d1 = forest.leaf_at(c - e * (h * 1.5))
        vu = own
        vd = own
        if up >= 0:
            if forest.is_hidden(up) == tack.u32(0):
                vu = forest.values[up]
        if down >= 0:
            if forest.is_hidden(down) == tack.u32(0):
                vd = forest.values[down]
        g[a] = (vu - vd) / (4.0 * h[a])
    return g


@tack.kernel
def gradient_walk(forest, out):
    # Each leaf's place by walking up through its parents.
    for n in range(out.shape[0]):
        g = tack.vec3(0.0)
        if forest.is_refined(n) == tack.u32(0) and forest.is_hidden(n) == tack.u32(0):
            lv, t, i, j, m = forest.cell_of(n)
            c, h = _centre(forest, lv, t, i, j, m)
            g = _new_gradient(forest, n, c, h)
        out[n] = g


@tack.kernel
def places_down(forest, level, first, count, root, i, j, k):
    # The nodes of one level give their children their places: top down, a launch a
    # level (``first``..``first + count`` the level's nodes).
    for e in range(count):
        n = first + e
        if level == 0:
            root[n] = forest.root_cell[n]
            i[n] = 0
            j[n] = 0
            k[n] = 0
        if forest.is_refined(n) == tack.u32(1):
            c = forest.first_child(n, level)
            for o in range(8):
                root[c + o] = root[n]
                i[c + o] = 2 * i[n] + (o & 1)
                j[c + o] = 2 * j[n] + ((o >> 1) & 1)
                k[c + o] = 2 * k[n] + ((o >> 2) & 1)


@tack.kernel
def gradient_places(forest, levels, root, i, j, k, out):
    for n in range(out.shape[0]):
        g = tack.vec3(0.0)
        if forest.is_refined(n) == tack.u32(0) and forest.is_hidden(n) == tack.u32(0):
            c, h = _centre(forest, levels[n], tack.i64(root[n]), i[n], j[n], k[n])
            g = _new_gradient(forest, n, c, h)
        out[n] = g


@tack.kernel
def node_levels(forest, out):
    for n in range(out.shape[0]):
        out[n] = forest.level_of(n)


@tack.kernel
def average_level(forest, level, first, count, sums, weights, out):
    # A level's nodes, finest first: a visible leaf its value by its volume, a
    # refined node its children's sums in child order.
    for e in range(count):
        n = first + e
        s = 0.0
        w = 0.0
        if forest.is_refined(n) == tack.u32(1):
            c = forest.first_child(n, level)
            for o in range(8):
                s += sums[c + o]
                w += weights[c + o]
            out[n] = -1.0                       # no visible leaf below (NaN in td's)
            if w > 0.0:
                out[n] = s / w
        else:
            out[n] = forest.values[n]
            if forest.is_hidden(n) == tack.u32(0):
                w = 1.0 / tack.f32(1 << (3 * level))
                s = forest.values[n] * w
        sums[n] = s
        weights[n] = w


# -- the run --------------------------------------------------------------------------


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GB


def load():
    """DWI's octree, its compact forest and today's descent tables (OctreeTents)."""
    o = np.load(f"{S}/o15159.npz")
    roots = td.rectilinear_grid(o["ax"], o["ay"], o["az"], dtype=tack.f32)
    octree = td.OctreeDataSet(roots, o["tree"], o["level"].astype(np.int64), o["key"],
                              fields={"tev": o["tev"]}, _ordered=True)
    del o
    n = octree.num_nodes
    print(f"{device}: {n} nodes; peak {peak():.1f} GB", flush=True)

    t = time.perf_counter()
    forest = CompactForest(octree, "tev")
    tack.sync()
    results["compact_build_s"] = time.perf_counter() - t
    t = time.perf_counter()
    tents = OctreeTents(octree, "tev", "leaf")
    tack.sync()
    results["tents_build_s"] = time.perf_counter() - t
    octree_bytes = sum(a.nbytes for a in (octree.tree, octree.level, octree.key, octree.marks))
    host_bytes = sum(a.nbytes for a in (octree._tree, octree._level, octree._key))
    tents_bytes = sum(a.nbytes for a in (tents.number, tents.table, tents.roots))
    results["bytes_per_node"] = {
        "octree device arrays (tree, level, key, marks)": octree_bytes / n,
        "octree host copies": host_bytes / n,
        "today's descent tables (number, table, roots)": tents_bytes / n,
        "compact structure": forest.nbytes() / n,
    }
    print(json.dumps(results, indent=1), flush=True)
    return octree, forest, tents, n


def main():
    octree, forest, tents, n = load()
    rng = np.random.default_rng(1)
    lo = np.array([forest.ox, forest.oy, forest.oz])
    span = np.array([forest.sx * forest.nx, forest.sy * forest.ny, forest.sz * forest.nz])
    P = 20_000_000
    random_points = tack.array((lo + rng.random((P, 3)) * span).astype(np.float32), tack.vec3(tack.f32))
    side = round(P ** (1 / 3))
    axes = [lo[a] + (np.arange(side) + 0.5) * span[a] / side for a in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    grid_points = tack.array(np.stack([x.ravel(), y.ravel(), z.ravel()], 1).astype(np.float32),
                             tack.vec3(tack.f32))
    del x, y, z
    for name, points in (("random", random_points), ("grid", grid_points)):
        out_old = tack.empty((len(points),), tack.i64)
        out_new = tack.empty((len(points),), tack.i64)
        t_old, _ = best(lambda: find_old(tents, points, out_old))
        t_new, _ = best(lambda: find_new(forest, points, out_new))
        compact_of = np.empty(n, np.int64)
        compact_of[forest.order] = np.arange(n)
        same = bool(np.array_equal(compact_of[out_old.numpy()], out_new.numpy()))
        results[f"lookup_{name}_ms"] = {"today": t_old, "compact": t_new, "same leaves": same}
        print(name, results[f"lookup_{name}_ms"], flush=True)
    del random_points, grid_points

    # average_up: today's filter, and the compact sweep.
    t_avg, averaged = best(lambda: td.average_up(octree, "tev"), runs=2)
    sums, weights = tack.empty((n,), tack.f32), tack.empty((n,), tack.f32)
    out = tack.empty((n,), tack.f32)
    level_start = forest.level_start.numpy()


    def compact_average():
        for lv in range(forest.nlevels - 1, -1, -1):
            first, stop = int(level_start[lv]), int(level_start[lv + 1])
            average_level(forest, lv, first, stop - first, sums, weights, out)


    t_cavg, _ = best(compact_average)
    want = np.asarray(averaged.fields["tev"].numpy())[forest.order]
    got = out.numpy()
    ok = np.isfinite(want) & (got != -1.0)
    results["average_up_ms"] = {"today (td.average_up)": t_avg, "compact": t_cavg,
                                "max rel diff": float(np.max(np.abs(got[ok] - want[ok]) /
                                                             np.maximum(np.abs(want[ok]), 1e-30)))}
    print(results["average_up_ms"], flush=True)
    del sums, weights, out, averaged

    # The neighbour-heavy kernel.
    g_old = tack.empty((n,), tack.vec3(tack.f32))
    t_g_old, _ = best(lambda: gradient_old(tents, octree.tree, octree.level, octree.key, g_old),
                      runs=2)
    g_walk = tack.empty((n,), tack.vec3(tack.f32))
    t_walk, _ = best(lambda: gradient_walk(forest, g_walk), runs=2)
    lv_arr = tack.empty((n,), tack.i32)
    root, ii, jj, kk = (tack.empty((n,), tack.i32) for _ in range(4))


    def by_places():
        node_levels(forest, lv_arr)
        for lv in range(forest.nlevels):
            first, stop = int(level_start[lv]), int(level_start[lv + 1])
            places_down(forest, lv, first, stop - first, root, ii, jj, kk)
        gradient_places(forest, lv_arr, root, ii, jj, kk, g_new)


    g_new = tack.empty((n,), tack.vec3(tack.f32))
    t_places, _ = best(by_places, runs=2)
    a = g_old.numpy()[forest.order]
    results["neighbour_gradient_ms"] = {
        "today (key decode + descents)": t_g_old,
        "compact, walking up": t_walk,
        "compact, places top down (20 B/node while it runs)": t_places,
        "same as today": bool(np.array_equal(a, g_walk.numpy()) and np.array_equal(a, g_new.numpy())),
    }
    print(results["neighbour_gradient_ms"], flush=True)
    del g_old, g_walk, g_new, lv_arr, root, ii, jj, kk

    t_grad, _ = best(lambda: td.gradients(octree, "tev"), runs=1)
    results["reference_ms"] = {"td.gradients (today's local fit)": t_grad}
    results["peak_GB"] = peak()
    print(json.dumps(results, indent=1), flush=True)
    with open(f"{S}/compact_{device}.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
