# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The dual mesh's contour over MPI ranks (study): `mpiexec -n 3 python dual_mpi.py`.
Each rank holds every size-th box of each level; rank 0 checks that the ranks'
triangles together are the single process's, triangle for triangle (as sets of
vertex positions), and that their union has no open edge where the single process's
has none."""
import os
import sys

import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from test_amr import amr_of, image

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset.algorithms._amr_dual import dual_grid
from tack.dataset.ghosts import Ghosts

SPECS = {
    "3 levels (a 2-level jump)": ([[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
                                   [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
                                   [((6, 6, 6), (4, 2, 2))]], [1.0, 0.5, 0.25], [2, 2],
                                  (3.2, 2.0, 1.9), 1.4, 0.0),
    "ratio 4": ([[((0, 0, 0), (6, 6, 6))], [((4, 4, 4), (12, 8, 8))]], [1.0, 0.25], [4],
                (2.6, 2.4, 2.3), 1.6, 0.0),
    "more boxes than ranks": ([[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4)),
                                ((0, 4, 0), (4, 4, 4)), ((4, 4, 0), (4, 4, 4))],
                               [((2, 2, 2), (4, 4, 4)), ((6, 2, 2), (4, 4, 4)),
                                ((2, 6, 2), (4, 4, 4)), ((6, 6, 2), (4, 4, 4))]],
                              [1.0, 0.5], [2], (4.0, 4.0, 2.0), 1.7, 0.0),
    "hidden cells (5%)": ([[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
                           [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
                           [((6, 6, 6), (4, 2, 2))]], [1.0, 0.5, 0.25], [2, 2],
                          (3.2, 2.0, 1.9), 1.4, 0.05),
}


def levels(spec, centre, hide):
    """The boxes of every level, the same on every rank: a radial cell field ``r`` and,
    with ``hide``, hidden cells drawn from a generator seeded by the box."""
    spec, spacing, _, _, _, _ = spec
    out = []
    for level, (boxes, h) in enumerate(zip(spec, spacing)):
        row = []
        for k, (lo, cells) in enumerate(boxes):
            box = image(lo, cells, h)
            c = td.cell_centers(box).values.numpy().reshape(-1, 3)
            box.fields["r"] = td.Field(td.Constant(box), tack.array(
                np.linalg.norm(c - np.asarray(centre), axis=1)))
            if hide:
                rng = np.random.default_rng(1000 * level + k)
                marks = np.where(rng.random(box.num_cells) < hide, Ghosts.HIDDENCELL, 0)
                box.ghosts = Ghosts(cells=tack.array(marks.astype(np.uint8)))
            row.append(box)
        out.append(row)
    return out


def triangles(amr, value):
    """The dual mesh's contour of ``r`` at ``value``: each triangle its three corners'
    positions, sorted, rounded."""
    surface = td.contour(dual_grid(amr, ["r"], crossing=("r", value)), "r", value)
    if not surface.num_cells:
        return []
    rows = np.asarray(surface.topology.connectivity.numpy()).reshape(-1, 3)
    x = np.round(surface.positions().astype(np.float64), 9)
    return [tuple(sorted(tuple(x[p]) for p in tri)) for tri in rows if len(set(tri)) == 3]


def open_edges(tris):
    """Edges of exactly one triangle, the triangles' corners matched by position."""
    from collections import Counter

    edges = Counter()
    for a, b, c in tris:
        for e in ((a, b), (b, c), (a, c)):
            edges[tuple(sorted(e))] += 1
    return sum(1 for n in edges.values() if n == 1)


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    tack.set_default_device("cpu")
    ok = True
    for name, spec in SPECS.items():
        _, _, ratios, centre, value, hide = spec
        every = levels(spec, centre, hide)
        mine = amr_of([level[comm.rank::comm.size] for level in every], ratios, world=world)
        gathered = comm.gather(triangles(mine, value), root=0)
        if comm.rank == 0:
            whole = triangles(amr_of(levels(spec, centre, hide), ratios), value)
            union = sorted(t for part in gathered for t in part)
            same = union == sorted(whole)
            ok &= same
            print(f"{name}: {len(whole)} triangles in one process, "
                  f"{[len(p) for p in gathered]} on {comm.size} ranks; the same: {same}; "
                  f"open edges {open_edges(whole)} in one, {open_edges(union)} together",
                  flush=True)
    if comm.rank == 0:
        print("ok" if ok else "DIFFERENT", flush=True)


if __name__ == "__main__":
    main()
