# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Contours of an octree from the dual cells the surface crosses alone (study):
the whole dual grid's contour, polygon for polygon, and VTK's HyperTreeGrid
contour."""

import numpy as np
import pytest
from test_octree_dual import _octree, _surface
from test_octrees import needs_vtk

import tack
import tack.dataset as td
from tack.dataset import octree_contour as oc
from tack.dataset import octree_filters as of
from tack.dataset.octree_dual import dual_grid

try:
    from vtkmodules.vtkFiltersHyperTree import vtkHyperTreeGridContour

    from tack.interop.vtk import dataset_to_vtk
except ImportError:
    pass


@pytest.fixture(autouse=True, params=["folded", "a kept kernel a level", "two levels a step",
                                      "counts on device", "two levels, counts on device",
                                      "a thread a child", "a thread a child, a kept kernel",
                                      "a thread an entry"])
def cpu(request, monkeypatch):
    # The descent's forms: the child rows tested as written (the default), or by
    # a kernel a level; two levels a step; and the counts left on the device
    # (as a GPU leaves the small levels'), launching over the level's node
    # count: forced here.
    if "kernel" in request.param:
        monkeypatch.setattr(oc, "_FOLD_TEST", False)
    if "two levels" in request.param:
        monkeypatch.setattr(oc, "_LEVELS_PER_STEP", 2)
    if "thread a" in request.param:
        what = "child" if "child" in request.param else "entry"
        monkeypatch.setattr(oc, "_threads", lambda device: what)
    if "on device" in request.param:
        monkeypatch.setattr(oc, "_reads_counts", lambda device, bound: False)
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


@needs_vtk
@pytest.mark.parametrize("dims", [(5, 4, 4), (5, 4, 1)])
@pytest.mark.parametrize("hide", [False, True])
def test_the_crossing_cells_are_the_dual_grids_that_cross(dims, hide):
    octree = _octree(dims, depth=5)
    if hide:
        s = octree.fields["phi"].numpy()
        octree = of.threshold(octree, "phi", np.percentile(s, 3), np.inf)
    whole = dual_grid(octree)
    corners = 8 if dims[2] > 1 else 4
    conn = np.asarray(whole.topology.connectivity.numpy()).reshape(-1, corners)
    phi = whole.fields["phi"].values.numpy()
    r = oc.ranges(octree, "phi")
    visible = octree.is_leaf & ((octree.marks.numpy() & td.Ghosts.HIDDENCELL) == 0)
    for value in np.percentile(octree.fields["phi"].numpy()[visible], [5, 30, 50, 85]):
        crossing = (phi[conn].min(axis=1) <= value) & (phi[conn].max(axis=1) >= value)
        expected = whole.geometry.values.numpy()[conn[crossing]].reshape(int(crossing.sum()), -1)
        expected = expected[np.lexsort(expected.T[::-1])]
        mine = oc.crossing_cells(octree, r, value)
        assert mine.num_cells == crossing.sum() > 0
        got = mine.geometry.values.numpy()[np.asarray(mine.topology.connectivity.numpy())]
        got = got.reshape(mine.num_cells, -1)
        np.testing.assert_array_equal(got[np.lexsort(got.T[::-1])], expected)


@needs_vtk
@pytest.mark.parametrize("depth", [4, 5])
def test_the_contour_is_vtks(depth):
    octree = _octree((5, 4, 4), depth)
    htg = dataset_to_vtk(octree)
    r = oc.ranges(octree, "phi")
    for value in (3.0, 6.0, 9.0):
        mine = _surface(dataset_to_vtk(oc.contour(octree, "phi", value, r)))
        reference = vtkHyperTreeGridContour()
        reference.SetInputData(htg)
        reference.SetInputArrayToProcess(0, 0, 0, 1, "phi")
        reference.SetNumberOfContours(1)
        reference.SetValue(0, value)
        reference.Update()
        theirs = _surface(reference.GetOutput())
        # The one-pass surface is the general contour of the crossing cells.
        cells = oc.crossing_cells(octree, r, value)
        general = td.contour(cells, "phi", value)
        assert _surface(dataset_to_vtk(general)) == mine
        assert oc.contour(octree, "phi", value, r).num_points == general.num_points
        assert mine[0] == theirs[0] > 0
        assert np.isclose(mine[1], theirs[1], rtol=1e-7)
        assert mine[2] == theirs[2]          # open only where the surface leaves the domain
        assert mine[3] == theirs[3]
        if value < 9.0:
            assert mine[2] == 0


@needs_vtk
def test_the_contour_carries_the_other_fields():
    """The octree's other fields at the surface's points, interpolated along each
    point's dual edge with the contoured field's weight: a linear field comes out as
    the same linear function of the points' positions."""
    octree = _octree((5, 4, 4), 4)
    c = octree.centers() + np.asarray(octree.origin)
    slope = np.array([0.5, -2.0, 3.0])
    octree.fields["psi"] = tack.array(c @ slope + 1.0, tack.f64)
    surface = oc.contour(octree, "phi", 6.0)
    assert surface.num_points > 0 and set(surface.fields) == {"phi", "psi"}
    points = surface.world_positions()
    np.testing.assert_allclose(surface.fields["psi"].values.numpy(), points @ slope + 1.0,
                               rtol=0, atol=1e-9)
