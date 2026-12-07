# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The box set (study): filters over every box at once against the same filters box by
box, concatenated."""
import os
import sys

import numpy as np

import tack
import tack.dataset as td

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from test_amr import hierarchy

from tack.dataset.box_set import box_set


def rows(a):
    """Rows sorted, for comparing sets of cells whatever their order."""
    a = np.asarray(a, np.float64).reshape(len(a), -1)
    return a[np.lexsort(a.T[::-1])]


def check(label, amr):
    print(label, amr)
    bs = box_set(amr)
    print(f"  box set: {bs.num_cells} cells, {bs.num_points} points, "
          f"{len(bs.topology.groups())} groups")
    boxes = [b for _, b in amr]
    # cell_centers: the same values, in the same order (the boxes' cells end to end).
    ours = td.cell_centers(bs).values.numpy().reshape(-1, 3)
    theirs = np.concatenate([td.cell_centers(b).values.numpy().reshape(-1, 3) for b in boxes])
    print(f"  cell_centers: same bits in order: {np.array_equal(ours, theirs)}")
    # threshold of a cell field: the same cells (by centre and value), any order.
    lo, hi = 2.0, 5.0
    t = td.threshold(bs, "c", lo, hi)
    parts = [td.threshold(b, "c", lo, hi) for b in boxes]
    n_box = sum(p.num_cells for p in parts)
    ours = np.column_stack([td.cell_centers(t).values.numpy().reshape(-1, 3),
                            t.fields["c"].values.numpy()]) if t.num_cells else np.zeros((0, 4))
    theirs = np.concatenate([np.column_stack([td.cell_centers(p).values.numpy().reshape(-1, 3),
                                              p.fields["c"].values.numpy()])
                             for p in parts if p.num_cells])
    print(f"  threshold [{lo}, {hi}]: {t.num_cells} cells against {n_box} box by box; "
          f"the same cells: {np.array_equal(rows(ours), rows(theirs))}")

    # Per-cell and per-point results: the same values in order, as fields of the
    # set's cells (points) against each box's, end to end.
    def same(name, of_set, of_box):
        a = np.asarray(arrays_of(of_set(bs)))
        b = np.concatenate([np.asarray(arrays_of(of_box(x))) for x in boxes])
        ok = a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))
        close = a.shape == b.shape and np.allclose(a, b, rtol=1e-12, atol=1e-12)
        print(f"  {name}: same bits in order: {ok}" + ("" if ok else f" (allclose {close})"))

    same("cell_quality", lambda d: td.cell_quality(d), lambda d: td.cell_quality(d))
    same("gradients of p at cells", lambda d: td.gradients(d, "p"), lambda d: td.gradients(d, "p"))
    same("point_elevation", lambda d: td.point_elevation(d), lambda d: td.point_elevation(d))
    for d in [bs, *boxes]:
        d.fields["x"] = td.cell_centers(d)
    same("magnitude of the cell centres", lambda d: td.magnitude(d, "x"),
         lambda d: td.magnitude(d, "x"))
    # threshold of a point field: every point of a cell within the range.
    t = td.threshold(bs, "p", 1.0, 3.0)
    parts = [td.threshold(b, "p", 1.0, 3.0) for b in boxes]
    ours = rows(td.cell_centers(t).values.numpy().reshape(-1, 3))
    theirs = rows(np.concatenate([td.cell_centers(p).values.numpy().reshape(-1, 3)
                                  for p in parts if p.num_cells]))
    print(f"  threshold of p: {t.num_cells} cells against {sum(p.num_cells for p in parts)}; "
          f"the same cells: {np.array_equal(ours, theirs)}")


def arrays_of(result):
    """A filter's result as one host array: a Field's values, a dataset's fields."""
    if hasattr(result, "values") and hasattr(result.values, "numpy"):
        return result.values.numpy()
    if hasattr(result, "fields"):
        return np.concatenate([f.values.numpy().reshape(len(f.values.numpy()), -1)
                               for f in result.fields.values()], axis=1)
    if isinstance(result, dict):
        return np.concatenate([np.asarray(v.values.numpy()).reshape(-1, 1) for v in result.values()], axis=1)
    raise TypeError(type(result))

tack.set_default_device("cpu")
check("Tack's 3-level 3D test hierarchy", hierarchy(d=3))
