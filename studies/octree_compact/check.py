# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The compact forest against OctreeDataSet: the same leaf for random points as
``OctreeTents.leaf_at``, and each node's parent, level, root and coordinates as its
key says, on random hyper tree grids (VTK's source)."""

import sys

import numpy as np
import vtkmodules.vtkCommonDataModel  # noqa: F401
from compact import CompactForest
from vtkmodules.vtkFiltersSources import vtkRandomHyperTreeGridSource

import tack
from tack.interop.vtk import vtk_to_dataset
from tack.rendering._octree import OctreeTents


def random_octree(dims, depth, seed, fraction=0.45):
    source = vtkRandomHyperTreeGridSource(dimensions=dims, max_depth=depth, seed=seed,
                                          split_fraction=fraction)
    source.Update()
    octree = vtk_to_dataset(source.GetOutput(), dtype=tack.f32)
    c = octree.centers() + np.asarray(octree.origin)
    octree.fields = {"phi": tack.array(np.linalg.norm(c - 0.13, axis=1).astype(np.float32))}
    return octree


@tack.kernel
def _find_old(tents, points, out):
    for i in range(points.shape[0]):
        n, size, depth, inside, fx, fy, fz = tents.leaf_at(points[i])
        out[i] = n


@tack.kernel
def _find_new(forest, points, out):
    for i in range(points.shape[0]):
        n, depth = forest.leaf_at(points[i])
        out[i] = n


@tack.kernel
def _cells(forest, level, root, i, j, k):
    for n in range(level.shape[0]):
        lv, t, a, b, c = forest.cell_of(n)
        level[n] = lv
        root[n] = t
        i[n] = a
        j[n] = b
        k[n] = c


def check(dims, depth, seed):
    octree = random_octree(dims, depth, seed)
    forest = CompactForest(octree, "phi")
    tents = OctreeTents(octree, "phi", "leaf")
    rng = np.random.default_rng(seed)
    lo = np.array([forest.ox, forest.oy, forest.oz])
    span = np.array([forest.sx * forest.nx, forest.sy * forest.ny, forest.sz * forest.nz])
    p = (lo + rng.random((100000, 3)) * span).astype(np.float32)
    points = tack.array(p, tack.vec3(tack.f32))
    old = tack.empty((len(p),), tack.i64)
    new = tack.empty((len(p),), tack.i64)
    _find_old(tents, points, old)
    _find_new(forest, points, new)
    compact_of = np.empty(forest.num_nodes, np.int64)
    compact_of[forest.order] = np.arange(forest.num_nodes)
    old = old.numpy()
    assert (old >= 0).all()
    np.testing.assert_array_equal(compact_of[old], new.numpy())
    n = forest.num_nodes
    arrays = [tack.empty((n,), tack.i64) for _ in range(5)]
    _cells(forest, *arrays)
    level, root, i, j, k = (a.numpy() for a in arrays)
    from tack.dataset.octree import _root_cells  # noqa: F401
    key = octree._key[forest.order]
    lv = np.asarray(octree._level)[forest.order]
    np.testing.assert_array_equal(level, lv)
    np.testing.assert_array_equal(root, octree._tree[forest.order])
    want = [np.zeros(n, np.int64) for _ in range(3)]
    for b in range(int(lv.max()) + 1):
        for a in range(3):
            want[a] |= ((key >> np.uint64(3 * b + a)) & np.uint64(1)).astype(np.int64) << b
    for a, got in enumerate((i, j, k)):
        np.testing.assert_array_equal(got, np.where(lv > 0, want[a], 0))
    print(f"ok: {dims} depth {depth}: {n} nodes, {forest.nlevels} levels, "
          f"structure {forest.nbytes() / n:.2f} B/node", flush=True)


if __name__ == "__main__":
    tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    for dims, depth, seed in [((3, 3, 3), 3, 1), ((5, 4, 4), 5, 7), ((9, 9, 9), 7, 3)]:
        check(dims, depth, seed)
