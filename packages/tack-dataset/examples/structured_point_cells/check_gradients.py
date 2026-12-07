# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Gradients of point fields at points by arithmetic (study) against the corner and
point-link path, bit for bit: images of f32 and f64, uneven spacing, one cell layer,
an AMR box set; a rotated image must take the old path."""
import importlib
import os
import sys

import numpy as np

import tack
import tack.dataset as td

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from test_amr import hierarchy

from tack.dataset.box_set import box_set

G = importlib.import_module("tack.dataset.algorithms.gradients")


def check(label, data, name, expect_fast=True):
    fast = G._grid_corners(data, data.fields[name])
    ours = td.gradients(data, name, at="points").values.numpy()
    kept = G._grid_corners
    G._grid_corners = lambda data, field: False
    try:
        theirs = td.gradients(data, name, at="points").values.numpy()
    finally:
        G._grid_corners = kept
    same = ours.dtype == theirs.dtype and np.array_equal(ours.view(np.uint8), theirs.view(np.uint8))
    print(f"  {label}: arithmetic {fast} (expected {expect_fast}), the same bits: {same}")
    return same and fast == expect_fast


rng = np.random.default_rng(0)
tack.set_default_device("cpu")
ok = True
for dims, spacing in [((9, 7, 5), (1.0, 1.0, 1.0)), ((9, 7, 5), (0.3, 1.7, 0.05)),
                      ((9, 7, 2), (1.0, 1.0, 1.0))]:
    for dtype in (tack.f64, tack.f32):
        grid = td.uniform_grid(dims, spacing=spacing, dtype=dtype)
        grid.fields["p"] = td.Field(td.H1(grid), tack.array(
            rng.random(grid.num_points).astype(dtype.numpy_dtype)))
        ok &= check(f"image {dims}, spacing {spacing}, {dtype}", grid, "p")
rotated = td.uniform_grid((6, 5, 4), direction=[[0, -1, 0], [1, 0, 0], [0, 0, 1]])
rotated.fields["p"] = td.Field(td.H1(rotated), tack.array(rng.random(rotated.num_points)))
ok &= check("a rotated image", rotated, "p", expect_fast=False)
bs = box_set(hierarchy(d=3))
ok &= check("box set of Tack's 3D test hierarchy", bs, "p")
print("ALL AS EXPECTED" if ok else "SOME DIFFER")
