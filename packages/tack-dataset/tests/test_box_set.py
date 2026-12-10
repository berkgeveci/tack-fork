# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The box set (``tack.dataset.box_set``): an AMR hierarchy's image boxes as one
dataset. Its cells, points and positions are the boxes' end to end; the filters that
take a hierarchy over it give what they give box by box, joined in the boxes' order
(``docs/design/plans/amr-box-sets.md``, D5); a filter that does not take one refuses
it by name."""

import numpy as np
import pytest
from test_amr import amr_of, image

import tack
import tack.dataset as td
from tack.dataset.amr import AMRDataSet

pytestmark = pytest.mark.quick

#: Three levels, ratio 2, in 2D and in 3D: two root boxes, level-1 boxes of two shapes
#: (one across the root boxes' seam), a level-2 box; refined cells under each.
SPECS = {
    2: [[((0, 0), (4, 8)), ((4, 0), (4, 8))],
        [((2, 2), (4, 4)), ((6, 2), (2, 4)), ((2, 10), (8, 4))],
        [((6, 6), (4, 4))]],
    3: [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
        [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2)), ((2, 2, 4), (2, 2, 2))],
        [((6, 6, 6), (4, 2, 2))]],
}


def _with_vectors(box):
    """``box`` with a point vector field ``v``: its points' positions, turned."""
    x = box.positions().astype(np.float32)
    v = np.stack([-x[:, 1], x[:, 0], 0.5 * x[:, 0] + 0.25], axis=1).astype(np.float32)
    box.fields["v"] = td.Field(td.H1(box), tack.array(v, tack.vec3()))
    return box


def hierarchy(d):
    levels = [[_with_vectors(image(lo, cells, h)) for lo, cells in level]
              for level, h in zip(SPECS[d], (1.0, 0.5, 0.25))]
    return amr_of(levels, [2, 2])


def _boxes(amr):
    return [box for _, box in amr]


@pytest.mark.parametrize("d", [2, 3])
def test_the_box_set_is_the_boxes_end_to_end(d):
    """Its cells and points are the boxes', end to end: counts, positions (each corner
    read in its own box, each point by its id), cell and point fields and marks."""
    amr = hierarchy(d)
    data = amr.box_set()
    boxes = _boxes(amr)
    assert data.num_cells == sum(b.num_cells for b in boxes)
    assert data.num_points == sum(b.num_points for b in boxes)
    np.testing.assert_array_equal(data.positions(),
                                  np.concatenate([b.positions() for b in boxes]))
    for name in ("c", "p", "v"):
        np.testing.assert_array_equal(
            data.fields[name].values.numpy(),
            np.concatenate([b.fields[name].values.numpy() for b in boxes]))
    np.testing.assert_array_equal(data.ghosts.cells.numpy(),
                                  np.concatenate([b.ghosts.cells.numpy() for b in boxes]))
    # Every cell's corners, as the views read them: cell_centers below holds them to
    # the boxes'; here the cells are as many as the groups say.
    assert sum(g.count for g in data.topology.groups()) == data.num_cells


@pytest.mark.parametrize("d", [2, 3])
def test_cell_centers_and_magnitude_of_a_hierarchy_are_the_boxes(d):
    """``cell_centers`` and ``magnitude`` of a hierarchy, over its box set, are the
    boxes' own, end to end, bit for bit."""
    amr = hierarchy(d)
    boxes = _boxes(amr)
    centers = td.cell_centers(amr)
    np.testing.assert_array_equal(
        centers.values.numpy(), np.concatenate([td.cell_centers(b).values.numpy()
                                                for b in boxes]))
    lengths = td.magnitude(amr, "v")
    np.testing.assert_array_equal(
        lengths.values.numpy(), np.concatenate([td.magnitude(b, "v").values.numpy()
                                                for b in boxes]))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("field, lower, upper", [("c", 1.0, 3.5), ("p", 0.5, 2.0)])
def test_threshold_of_a_hierarchy_is_the_boxes_appended(d, field, lower, upper):
    """``threshold`` of a hierarchy, over its box set, keeps the cells box by box
    keeps, refined cells left out: the boxes' outputs appended in the boxes' order,
    points, cells and fields bit for bit."""
    amr = hierarchy(d)
    whole = td.threshold(amr, field, lower, upper)
    parts = [td.threshold(b, field, lower, upper) for b in _boxes(amr)]
    assert whole.num_cells == sum(p.num_cells for p in parts) > 0
    np.testing.assert_array_equal(whole.positions(),
                                  np.concatenate([p.positions() for p in parts]))
    offsets = np.cumsum([0] + [p.num_points for p in parts])[:-1]
    connectivity = np.concatenate([
        np.asarray(p.topology.connectivity.numpy(), np.int64) + o
        for p, o in zip(parts, offsets)])
    np.testing.assert_array_equal(np.asarray(whole.topology.connectivity.numpy(), np.int64),
                                  connectivity)
    for name in ("c", "p", "v"):
        np.testing.assert_array_equal(
            whole.fields[name].values.numpy(),
            np.concatenate([p.fields[name].values.numpy() for p in parts]))
    # No refined cell is kept: the whole hierarchy's cells, each counted once.
    refined = sum(int(((b.ghosts.cells.numpy() & td.Ghosts.REFINEDCELL) != 0).sum())
                  for b in _boxes(amr))
    assert refined > 0


def test_filters_not_on_the_list_refuse_a_hierarchy_by_name():
    """A filter that does not take a hierarchy says so, by its name, with the box set,
    the box loop and the filters that do take one; one outside ``on_inputs_device``
    says so too, through the attribute it reached for."""
    amr = hierarchy(3)
    with pytest.raises(TypeError, match=r"contour\(\) does not take an AMRDataSet.*box_set"):
        td.contour(amr, "p", 1.0)
    with pytest.raises(TypeError, match=r"slice\(\) does not take an AMRDataSet"):
        td.slice(amr, (1, 1, 1), (0, 0, 1))
    with pytest.raises(AttributeError, match=r"does not take an AMRDataSet.*\.fields"):
        _ = amr.fields
    assert not hasattr(amr, "topology")
    # The box set itself is a dataset: any filter runs over it.
    assert td.contour(amr.box_set(), "p", 1.0).num_cells > 0
    assert isinstance(amr, AMRDataSet)


def test_a_box_set_refuses_boxes_other_than_images():
    """Rectilinear or curvilinear boxes are refused, naming the box loop."""
    from test_amr import hierarchy as amr_hierarchy

    amr = amr_hierarchy("rectilinear", d=3)
    with pytest.raises(NotImplementedError, match="image boxes"):
        amr.box_set()


def test_box_sets_across_mpi_ranks(mpiexec):
    """Over 2 and 3 MPI ranks, a rank holding no boxes among the cases
    (``_box_set_mpi.py``), every rank on this test's device."""
    import os

    from tack.runtime.dispatch import get_backend

    script = os.path.join(os.path.dirname(__file__), "_box_set_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script, get_backend().name)
        assert run.returncode == 0 and run.stdout.count("ok:") == 4, run.stdout + run.stderr


@pytest.mark.parametrize("d", [2, 3])
def test_a_field_of_the_box_set_goes_back_onto_the_boxes(d):
    """``with_field`` puts a field of the box set on every box, each box's share a view
    of the field's one array, and leaves the hierarchy it came from as it was; the new
    hierarchy's box set has the field too."""
    amr = hierarchy(d)
    speed = td.magnitude(amr, "v")
    out = amr.with_field("speed", speed)
    assert isinstance(out, AMRDataSet) and out.num_levels == amr.num_levels
    def root(values):
        return getattr(values._buffer, "_root", values._buffer)

    for (_, before), (_, after) in zip(amr, out):
        assert "speed" not in before.fields
        np.testing.assert_array_equal(after.fields["speed"].values.numpy(),
                                      td.magnitude(before, "v").values.numpy())
        assert root(after.fields["speed"].values) is root(speed.values)  # a view, no copy
        assert after.topology is before.topology and after.ghosts is before.ghosts
        assert after.sets is not before.sets and dict(after.sets) == dict(before.sets)
    np.testing.assert_array_equal(out.box_set().fields["speed"].values.numpy(),
                                  speed.values.numpy())
    # Cell fields too, and a field from another hierarchy's box set is refused.
    centers = out.with_field("centers", td.cell_centers(out))
    assert set(next(iter(centers))[1].fields) >= {"speed", "centers"}
    with pytest.raises(ValueError, match="box set"):
        out.with_field("again", td.magnitude(hierarchy(d), "v"))


@pytest.mark.parametrize("d", [2, 3])
def test_one_level_and_each_cells_level(d):
    """``level=`` takes one level's boxes alone, as those boxes give it one by one;
    ``level_field=True`` gives each cell ``threshold`` keeps its box's level."""
    amr = hierarchy(d)
    for level in range(amr.num_levels):
        boxes = [b for lv, b in amr if lv == level]
        np.testing.assert_array_equal(
            td.magnitude(amr, "v", level=level).values.numpy(),
            np.concatenate([td.magnitude(b, "v").values.numpy() for b in boxes]))
        kept = td.threshold(amr, "c", 0.0, 100.0, level=level)
        assert kept.num_cells == sum(td.threshold(b, "c", 0.0, 100.0).num_cells
                                     for b in boxes)
    whole = td.threshold(amr, "c", 0.0, 100.0, level_field=True)
    expected = np.concatenate([np.full(td.threshold(b, "c", 0.0, 100.0).num_cells, lv)
                               for lv, b in amr])
    np.testing.assert_array_equal(whole.fields["level"].values.numpy(), expected)
    assert set(np.unique(expected)) == set(range(amr.num_levels))
    with pytest.raises(ValueError, match="for an AMRDataSet"):
        td.threshold(next(iter(amr))[1], "c", 0.0, 1.0, level=0)


def test_the_point_buckets_are_as_large_as_the_smallest_box():
    """A bucket of the points' table has as many points as the smallest box, rounded
    down to a power of two, at least 16, so a lookup steps through one box at most
    (the boxes above, smaller than that, step through more: their positions are held
    to the boxes' above)."""
    from tack.dataset.box_set import _bucket_shift

    assert _bucket_shift([0, 729, 1458]) == 9                 # 8^3 cells
    assert _bucket_shift([0, 4913, 4913 + 729]) == 9          # the smaller decides
    assert _bucket_shift([0, 17 ** 3, 2 * 17 ** 3]) == 12     # AMR-Wind's 16^3
    assert _bucket_shift([0, 15, 30]) == 4                    # at least 16
    amr = hierarchy(3)
    data = amr.box_set()
    assert data.geometry.values.shift == 4


@pytest.mark.parametrize("d", [2, 3])
def test_a_level_with_its_refined_cells(d):
    """``box_set(level=k, refined=True)`` takes the level's cells a finer level covers
    as its own, to compare the coarse level with the finer data: every cell of the
    level is visible, its marks a copy without the refined bits, the hierarchy's
    unchanged. It takes one level."""
    from tack.dataset.ghosts import Ghosts

    amr = hierarchy(d)
    before = amr.box_set().ghosts.cells.numpy().copy()
    for level in range(amr.num_levels):
        boxes = [b for lv, b in amr if lv == level]
        data = amr.box_set(level=level, refined=True)
        cells = data.ghosts.cells.numpy()
        points = data.ghosts.points.numpy()
        assert not (cells & Ghosts.REFINEDCELL).any()
        assert not (points & Ghosts.REFINEDPOINT).any()
        masked = amr.box_set(level=level).ghosts.cells.numpy()
        np.testing.assert_array_equal(cells, masked & ~np.uint8(Ghosts.REFINEDCELL))
        kept = td.threshold(data, "c", -1e30, 1e30)
        assert kept.num_cells == sum(b.num_cells for b in boxes)
        if level < amr.num_levels - 1:
            assert (masked & Ghosts.REFINEDCELL).any()
    np.testing.assert_array_equal(amr.box_set().ghosts.cells.numpy(), before)
    with pytest.raises(ValueError, match="one level"):
        amr.box_set(refined=True)
