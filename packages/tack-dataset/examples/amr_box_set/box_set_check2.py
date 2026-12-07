# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The box set (study), the everyday filters that derive structure or drop masked cells:
projection to points, gradients at points, contour, slice, clip, surfaces, integrals;
each against the same filter box by box, concatenated."""
import os
import sys
import traceback

import numpy as np

import tack
import tack.dataset as td

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from test_amr import hierarchy  # noqa: E402

from tack.dataset.box_set import box_set  # noqa: E402


def centres(d):
    """A result's cells by centre, sorted: a set to compare whatever the order."""
    if not d.num_cells:
        return np.zeros((0, 3))
    a = np.round(td.cell_centers(d).values.numpy().reshape(-1, 3).astype(np.float64), 9)
    return a[np.lexsort(a.T[::-1])]


def report(name, run):
    try:
        print(f"  {name}: {run()}")
    except Exception as e:  # a study: say what failed and go on
        print(f"  {name}: FAILED {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc(limit=3, file=sys.stdout)


tack.set_default_device("cpu")
amr = hierarchy(d=3)
bs = box_set(amr)
boxes = [b for _, b in amr]
print("Tack's 3-level 3D test hierarchy", amr, "as a box set of", bs.num_cells, "cells")


def projected():
    ours = td.project(bs, "c", td.H1(bs)).values.numpy()
    theirs = np.concatenate([td.project(b, "c", td.H1(b)).values.numpy() for b in boxes])
    return f"same bits in order: {np.array_equal(ours, theirs)}"


def gradients_at_points():
    ours = td.gradients(bs, "p", at="points").values.numpy()
    theirs = np.concatenate([td.gradients(b, "p", at="points").values.numpy() for b in boxes])
    return f"same bits in order: {np.array_equal(ours, theirs)}"


def geometry(name, of):
    def run():
        ours = of(bs)
        parts = [of(b) for b in boxes]
        theirs = np.concatenate([centres(p) for p in parts]) if parts else np.zeros((0, 3))
        theirs = theirs[np.lexsort(theirs.T[::-1])]
        return (f"{ours.num_cells} cells against {sum(p.num_cells for p in parts)} box by box; "
                f"the same cells: {np.array_equal(centres(ours), theirs)}")
    report(name, run)


def integrals():
    ours = td.integrate(bs, fields=["c"])
    parts = [td.integrate(b, fields=["c"]) for b in boxes]
    a = {k: float(np.asarray(v)) for k, v in ours.values.items()}
    b = {k: float(sum(np.asarray(p.values[k]) for p in parts)) for k in a}
    return f"{a} against the boxes' sum {b}"


report("project c to points", projected)
report("gradients of p at points", gradients_at_points)
geometry("contour of p at 1.3", lambda d: td.contour(d, "p", 1.3))
geometry("slice_plane x = 1.1", lambda d: td.slice_plane(d, (1.1, 0, 0), (1, 0, 0)))
geometry("clip by p at 1.3", lambda d: td.clip(d, "p", 1.3))
geometry("extract_surface", lambda d: td.extract_surface(d))
report("integrate c", integrals)
