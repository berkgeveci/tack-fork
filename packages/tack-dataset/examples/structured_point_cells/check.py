# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Cell values projected to points by arithmetic (study) against the point links' path,
bit for bit: structured grids of every dimension, a single cell layer, f32 and f64,
vectors, and an AMR box set."""
import os
import sys

import numpy as np

import tack
import tack.dataset as td
from tack.dataset.topology import StructuredTopology

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from test_amr import hierarchy  # noqa: E402

from tack.dataset.box_set import BoxSetTopology, box_set  # noqa: E402


def both(data, name):
    """``project`` of ``name`` to points: by arithmetic, then through the links."""
    ours = td.project(data, name, td.H1(data)).values.numpy()
    kind = type(data.topology)
    kept = kind.point_grids
    try:
        del kind.point_grids
        theirs = td.project(data, name, td.H1(data)).values.numpy()
    finally:
        kind.point_grids = kept
    return ours, theirs


def check(label, data, name):
    ours, theirs = both(data, name)
    same = ours.dtype == theirs.dtype and np.array_equal(ours.view(np.uint8), theirs.view(np.uint8))
    print(f"  {label}: {data.num_points} points, the same bits: {same}")
    return same


rng = np.random.default_rng(0)
tack.set_default_device("cpu")
ok = True
for dims in [(9, 7, 5), (9, 7, 2), (9, 7), (9,)]:
    for dtype in (tack.f64, tack.f32):
        grid = td.uniform_grid(dims, dtype=dtype)
        assert isinstance(grid.topology, StructuredTopology)
        values = rng.random(grid.num_cells).astype(dtype.numpy_dtype)
        grid.fields["c"] = td.Field(td.Constant(grid), tack.array(values))
        ok &= check(f"image {dims}, {dtype}", grid, "c")
grid = td.uniform_grid((6, 5, 4))
vectors = rng.random((grid.num_cells, 3)).astype(np.float32)
grid.fields["v"] = td.Field(td.Constant(grid), tack.array(vectors, tack.vec3(tack.f32)))
ok &= check("image (6, 5, 4), 3-vectors", grid, "v")
bs = box_set(hierarchy(d=3))
assert isinstance(bs.topology, BoxSetTopology)
ok &= check("box set of Tack's 3D test hierarchy", bs, "c")
print("ALL THE SAME" if ok else "SOME DIFFER")
