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
    with pytest.raises(TypeError, match=r"shrink\(\) does not take an AMRDataSet.*box_set"):
        td.shrink(amr)
    with pytest.raises(TypeError, match=r"warp\(\) does not take an AMRDataSet"):
        td.warp(amr, "v")
    with pytest.raises(AttributeError, match=r"does not take an AMRDataSet.*\.fields"):
        _ = amr.fields
    assert not hasattr(amr, "topology")
    # The box set itself is a dataset: any filter runs over it.
    assert td.clip(amr.box_set(), "p", 1.0).num_cells > 0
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


def _cells_by_corners(data, fields=()):
    """Each cell as its corners' positions (sorted), with the values of ``fields`` on
    it, as a sorted list of tuples: a dataset's cells up to the order of its cells and
    points."""
    if not data.num_cells:
        return []
    if not hasattr(data.topology, "offsets"):        # a structured grid: its cells listed
        data = td.extract_cells(data, tack.array(np.arange(data.num_cells, dtype=np.int64)),
                                fields=list(fields))
    x = data.positions()
    offsets = np.asarray(data.topology.offsets.numpy(), np.int64)
    rows = np.asarray(data.topology.connectivity.numpy(), np.int64)
    values = [data.fields[n].values.numpy().reshape(data.num_cells, -1) for n in fields]
    out = []
    for c in range(data.num_cells):
        corners = tuple(sorted(map(tuple, x[rows[offsets[c]:offsets[c + 1]]].tolist())))
        out.append((corners, *[tuple(v[c].tolist()) for v in values]))
    return sorted(out)


def _appended_cells(parts, fields=()):
    return sorted(c for p in parts if p.num_cells for c in _cells_by_corners(p, fields))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("value", [0.9, 1.6])
def test_contour_of_a_hierarchy_is_each_boxs_contour(d, value):
    """``contour`` of a hierarchy, by flying edges over its groups stacked, makes the
    cells each box makes (triangles in 3D, lines in 2D), exactly, refined cells left
    out, carrying the boxes' cell field to each cell as box by box carries it."""
    amr = hierarchy(d)
    whole = td.contour(amr, "p", value, fields=["c"])
    parts = [td.contour(b, "p", value, fields=["c"]) for b in _boxes(amr)]
    assert whole.num_cells == sum(p.num_cells for p in parts) > 0
    assert _cells_by_corners(whole, ["c"]) == _appended_cells(parts, ["c"])
    # Its cells are the box set's general path's too, which extracts the cells first.
    general = td.contour(amr.box_set(), amr.box_set().fields["p"], value)
    assert general.num_cells == whole.num_cells


def test_slice_of_a_hierarchy_is_each_boxs_slice():
    """``slice_plane`` of a hierarchy makes each box's triangles exactly, the boxes the
    plane cannot cut left out, with each triangle's level on request; a plane past
    every box makes nothing."""
    amr = hierarchy(3)
    origin, normal = (2.1, 1.7, 1.3), (0.2, 0.3, 1.0)
    whole = td.slice_plane(amr, origin, normal, fields=["c"], level_field=True)
    parts = [td.slice_plane(b, origin, normal, fields=["c"]) for b in _boxes(amr)]
    assert whole.num_cells == sum(p.num_cells for p in parts) > 0
    assert _cells_by_corners(whole, ["c"]) == _appended_cells(parts, ["c"])
    levels = {lv for lv, b in amr for _ in range(1)
              if td.slice_plane(b, origin, normal).num_cells}
    assert set(np.unique(whole.fields["level"].values.numpy())) == levels
    assert td.slice_plane(amr, (100.0, 0.0, 0.0), (1.0, 0.0, 0.0)).num_cells == 0
    one = td.slice_plane(amr, origin, normal, level=1)
    assert one.num_cells == sum(td.slice_plane(b, origin, normal).num_cells
                                for lv, b in amr if lv == 1)


def test_stacked_fields_are_views_but_the_cut_one():
    """``stacked`` puts the box set's fields in each group's stacked order as views of
    its arrays, copying only those named ``copied`` (the field contour cuts), so a
    cut carrying every field does not copy every field."""
    from tack.dataset.box_set import stacked

    data = hierarchy(3).box_set()
    views = stacked(data, copied=("p",))
    copies = stacked(data, copied=("p", "c", "v"))
    assert len(views) == len(copies) > 1
    for view, copy in zip(views, copies):
        assert isinstance(view.fields["p"].values, tack.Array)
        for name in ("c", "v"):
            assert not isinstance(view.fields[name].values, tack.Array)
            assert isinstance(copy.fields[name].values, tack.Array)
            np.testing.assert_array_equal(
                tack.arrays.materialize(view.fields[name].values).numpy(),
                copy.fields[name].values.numpy())


def _ghost_layer_points(amr, name, of=None):
    """Each box's points' values from ``ghost_cells(amr, 1)``'s grown boxes, each
    projected to its points (a point's cells there: its own box's and the siblings'
    copied around it), and whether each point's cells around it all lie in boxes of
    its level: per box, ``(values, complete)``."""
    grown = td.ghost_cells(amr, 1)
    out = []
    d = amr.dimension
    for level in range(amr.num_levels):
        boxes = amr.boxes(level)
        for k, ((_, box), gbox) in enumerate(zip(
                [(lv, b) for lv, b in amr if lv == level], list(grown.levels[level]))):
            lo, hi = boxes[k]
            elo = grown._extents[level][k][0]
            shift = lo - elo
            values = (td.project(gbox, name, td.H1(gbox)) if of is None
                      else of(gbox)).values.numpy()
            gdims = list(gbox.topology.point_dims) + [1] * (3 - d)
            dims = list(box.topology.point_dims) + [1] * (3 - d)
            ii, jj, kk = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")
            ii, jj, kk = (a.transpose(2, 1, 0).reshape(-1) for a in (ii, jj, kk))
            at = (ii + shift[0]) + gdims[0] * ((jj + shift[1]) + gdims[1] * (kk + shift[2]))
            complete = np.ones(len(at), bool)
            for n, (i, j, kz) in enumerate(zip(ii, jj, kk)):
                for corner in np.ndindex(*([2] * d)):
                    q = np.array([i, j, kz][:d]) + lo[:d] - 1 + np.array(corner)
                    inside = np.all((boxes[:, 0, :d] <= q) & (q < boxes[:, 1, :d]), axis=1)
                    if not inside.any():
                        complete[n] = False
            out.append((values[at], complete))
    return out


@pytest.mark.parametrize("d", [2, 3])
def test_project_of_a_hierarchy_reads_across_box_faces(d):
    """``project`` of a hierarchy's cell field to points reads each point's cells in
    its level, across box faces: where every cell around a point is in its level, the
    point is a ghost layer's projection's, bit for bit (the cells summed in the same
    order); a point several boxes share takes one value in all of them (no seams);
    point values to cells stay each box's own, bit for bit. A space's class or a space
    of the box set names the target."""
    amr = hierarchy(d)
    boxes = _boxes(amr)
    to_points = td.project(amr, "c", td.H1)
    data = amr.box_set(["c"])
    np.testing.assert_array_equal(td.project(amr, "c", td.H1(data)).values.numpy(),
                                  to_points.values.numpy())
    ours = to_points.values.numpy()
    starts = np.cumsum([0] + [b.num_points for b in boxes])
    seen, complete_points = {}, 0
    for k, (box, (theirs, complete)) in enumerate(zip(boxes, _ghost_layer_points(amr, "c"))):
        mine = ours[starts[k]:starts[k + 1]]
        np.testing.assert_array_equal(mine[complete], theirs[complete])
        complete_points += int(complete.sum())
        level = next(lv for lv, b in amr if b is box)
        for x, v in zip(map(tuple, box.positions().tolist()), mine.tolist()):
            assert seen.setdefault((level, x), v) == v, (level, x)        # one value
    assert complete_points > 0
    to_cells = td.project(amr, "p", td.Constant)
    np.testing.assert_array_equal(
        to_cells.values.numpy(),
        np.concatenate([td.project(b, "p", td.Constant(b)).values.numpy() for b in boxes]))
    with pytest.raises(ValueError, match="space of its box set"):
        td.project(amr, "c", td.H1(boxes[0]))
    # One level: to points, that level's points of the whole; to cells, its boxes'
    # own; a space of another box set is refused, naming the level's.
    for level in range(amr.num_levels):
        first = next(k for k, (lv, _) in enumerate(amr) if lv == level)
        count = sum(b.num_points for lv, b in amr if lv == level)
        np.testing.assert_array_equal(
            td.project(amr, "c", td.H1, level=level).values.numpy(),
            ours[starts[first]:starts[first] + count])
        mine = [b for lv, b in amr if lv == level]
        np.testing.assert_array_equal(
            td.project(amr, "p", td.Constant, level=level).values.numpy(),
            np.concatenate([td.project(b, "p", td.Constant(b)).values.numpy()
                            for b in mine]))
    with pytest.raises(ValueError, match=r"amr\.box_set\(level=1\)"):
        td.project(amr, "c", td.H1(data), level=1)


def test_contour_of_a_hierarchys_cell_field():
    """A cell field contoured through its projection (project, with_field, contour):
    each box's contour of its share of the projected field, which the boxes now agree
    on where they meet."""
    amr = hierarchy(3)
    moved = amr.with_field("cp", td.project(amr, "c", td.H1))
    whole = td.contour(moved, "cp", 1.6)
    parts = [td.contour(b, "cp", 1.6) for _, b in moved]
    assert whole.num_cells > 0
    assert _cells_by_corners(whole) == _appended_cells(parts)


@pytest.mark.parametrize("d", [2, 3])
def test_gradients_and_flow_quantities_of_a_hierarchy_are_the_boxes(d):
    """``gradients`` of a hierarchy's point field at its cells, and ``flow_quantities``
    of a vector field's, over its box set, are the boxes' own, bit for bit; so is the
    gradient of a cell field through its projection across box faces. A cell field
    itself and gradients at the points are refused, naming the remedy."""
    amr = hierarchy(d)
    boxes = _boxes(amr)

    def each(f):
        return np.concatenate([f(b) for b in boxes])

    np.testing.assert_array_equal(td.gradients(amr, "p").values.numpy(),
                                  each(lambda b: td.gradients(b, "p").values.numpy()))
    moved = amr.with_field("grad_v", td.gradients(amr, "v"))
    np.testing.assert_array_equal(moved.box_set(["grad_v"]).fields["grad_v"].values.numpy(),
                                  each(lambda b: td.gradients(b, "v").values.numpy()))
    flow = td.flow_quantities(moved, "grad_v")
    theirs = [td.flow_quantities(b, td.gradients(b, "v")) for b in boxes]
    for name in ("divergence", "vorticity", "q_criterion"):
        np.testing.assert_array_equal(
            getattr(flow, name).values.numpy(),
            np.concatenate([getattr(t, name).values.numpy() for t in theirs]))
    # A cell field through its projection across faces.
    projected = amr.with_field("cp", td.project(amr, "c", td.H1))
    np.testing.assert_array_equal(
        td.gradients(projected, "cp").values.numpy(),
        np.concatenate([td.gradients(b, "cp").values.numpy() for _, b in projected]))
    with pytest.raises(ValueError, match="project it to the points first"):
        td.gradients(amr, "c")
    for level in range(amr.num_levels):
        np.testing.assert_array_equal(
            td.gradients(amr, "p", level=level).values.numpy(),
            np.concatenate([td.gradients(b, "p").values.numpy()
                            for lv, b in amr if lv == level]))


@tack.kernel
def _listed_face_points(faces, out):
    for s in range(faces.total):
        b, i, j, k = faces.point(s)
        out[s, 0] = b
        out[s, 1] = i
        out[s, 2] = j
        out[s, 3] = k


@pytest.mark.parametrize("cells", [(1, 1, 1), (1, 3, 2), (3, 1, 4), (4, 5, 6), (3, 4, 0),
                                   (1, 1, 0), (5, 1, 0)])
def test_face_points_are_each_point_with_a_cell_outside_its_box(cells):
    """Projection across faces recomputes only the points on boxes' faces
    (``_FacePoints``): each point with a cell around it outside its box, once, in
    every box of a group (a 2D box, ``cz`` 0 here, one point layer)."""
    from tack.dataset.algorithms._amr_faces import _FacePoints
    from tack.dataset.algorithms.project import _GridPoints

    cx, cy, cz = cells
    nz = cz + 1 if cz else 1
    boxes = tack.array(np.array([4, 1], np.int64), tack.i64)
    grid = _GridPoints(cx, cy, max(cz, 1), cx + 1, cy + 1, nz, boxes,
                       tack.zeros((5,), tack.i64), tack.zeros((5,), tack.i64))
    faces = _FacePoints(grid)
    out = tack.empty((faces.total, 4), tack.i64)
    _listed_face_points(faces, out)
    listed = sorted(map(tuple, out.numpy().tolist()))
    expected = sorted((b, i, j, k) for b in range(2) for k in range(nz)
                      for j in range(cy + 1) for i in range(cx + 1)
                      if i in (0, cx) or j in (0, cy) or (cz and k in (0, cz)))
    assert listed == expected


@tack.kernel
def _found_in_table(table, level, q, closed, out):
    for i in range(q.shape[0]):
        out[i] = table.find(level, q[i, 0], q[i, 1], q[i, 2], closed, -1, table.count + 1)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("closed", [0, 1])
def test_the_box_table_finds_the_lowest_box_holding_an_index(d, closed):
    """The hierarchy's ``BoxTable`` (D8) finds, for any cell or point index of a
    level, the lowest box of that level holding it (``[lo, hi)``, or closed), as a
    search of every box does; it is made once a device and kept."""
    from tack.dataset._box_table import box_table

    amr = hierarchy(d)
    table = box_table(amr, tack.get_default_device())
    assert box_table(amr, tack.get_default_device()) is table
    rng = np.random.default_rng(7)
    for level in range(amr.num_levels):
        boxes = amr._boxes[level]
        lo, hi = amr.level_domain(level)
        q = np.zeros((400, 3), np.int64)
        q[:, :d] = rng.integers(lo[:d] - 2, hi[:d] + 3, size=(400, d))
        out = tack.empty((400,), tack.i64)
        _found_in_table(table, level, tack.array(q, tack.i64), closed, out)
        upper = boxes[:, 1, :d] + (1 if closed else 0)
        inside = np.all((boxes[None, :, 0, :d] <= q[:, None, :d])
                        & (q[:, None, :d] < upper[None]), axis=2)
        expected = np.where(inside.any(axis=1), inside.argmax(axis=1) + table.starts[level], -1)
        np.testing.assert_array_equal(out.numpy(), expected)



@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name", ["p", "v"])
def test_gradients_at_the_points_of_a_hierarchy_read_across_box_faces(name, d):
    """``gradients`` at the points of a 3D hierarchy's point field find a point's cells
    in its level, across box faces: inside a box each box's own, bit for bit; where
    every cell around a point is in its level, the gradient at the point of a ghost
    layer's grown box, bit for bit; one value at a point boxes share; ``level=`` that
    level's points; in 2D as in 3D."""
    amr = hierarchy(d)
    boxes = _boxes(amr)
    ours = td.gradients(amr, name, at="points").values.numpy()
    starts = np.cumsum([0] + [b.num_points for b in boxes])
    ghosts = _ghost_layer_points(amr, name, lambda b: td.gradients(b, name, at="points"))
    seen, complete_points = {}, 0
    for k, (box, (theirs, complete)) in enumerate(zip(boxes, ghosts)):
        mine = ours[starts[k]:starts[k + 1]]
        alone = td.gradients(box, name, at="points").values.numpy()
        dims = list(box.topology.point_dims) + [1] * (3 - d)
        ii, jj, kk = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")
        ii, jj, kk = (a.transpose(2, 1, 0).reshape(-1) for a in (ii, jj, kk))
        inside = ((ii > 0) & (ii < dims[0] - 1) & (jj > 0) & (jj < dims[1] - 1)
                  & ((kk > 0) & (kk < dims[2] - 1) if d == 3 else True))
        np.testing.assert_array_equal(mine[inside], alone[inside])
        np.testing.assert_array_equal(mine[complete], theirs[complete])
        complete_points += int((complete & ~inside).sum())
        level = next(lv for lv, b in amr if b is box)
        for x, v in zip(map(tuple, box.positions().tolist()), mine.tolist()):
            assert seen.setdefault((level, x), v) == v, (level, x)        # one value
    assert complete_points > 0
    for level in range(amr.num_levels):
        first = next(k for k, (lv, _) in enumerate(amr) if lv == level)
        count = sum(b.num_points for lv, b in amr if lv == level)
        np.testing.assert_array_equal(
            td.gradients(amr, name, at="points", level=level).values.numpy(),
            ours[starts[first]:starts[first] + count])



def _per_entity(out):
    """A filter's output as host arrays by name: a field's values, a dict's or a
    named tuple's fields'."""
    if isinstance(out, td.Field):
        return {"": out.values.numpy()}
    items = out.items() if isinstance(out, dict) else out._asdict().items()
    return {k: v.values.numpy() for k, v in items}


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name, run", [
    ("dot", lambda data, **k: td.dot(data, "v", "v", **k)),
    ("cross", lambda data, **k: td.cross(data, "v", "v", **k)),
    ("log_values", lambda data, **k: td.log_values(data, "c", **k)),
    ("implicit_values", lambda data, **k: td.implicit_values(
        data, td.implicit.Sphere((1.0, 1.0, 0.5), 1.5), **k)),
    ("point_elevation", lambda data, **k: td.point_elevation(
        data, (0, 0, 0), (2, 3, 1), **k)),
    ("values_at_centers", lambda data, **k: td.values_at_centers(data, "p", **k)),
    ("cell_geometry", lambda data, **k: td.cell_geometry(data, **k)),
    ("cell_quality", lambda data, **k: td.cell_quality(data, **k)),
])
def test_field_filters_of_a_hierarchy_are_the_boxes(d, name, run):
    """Filters giving a value an entity, of a hierarchy over its box set, are the
    boxes' own end to end, bit for bit, by level too; each is on ``FILTERS``."""
    from tack.dataset.box_set import FILTERS

    assert name in FILTERS
    amr = hierarchy(d)
    whole = _per_entity(run(amr))
    parts = [_per_entity(run(b)) for b in _boxes(amr)]
    assert whole.keys() == parts[0].keys()
    for key in whole:
        np.testing.assert_array_equal(whole[key], np.concatenate([p[key] for p in parts]))
    for level in range(amr.num_levels):
        mine = _per_entity(run(amr, level=level))
        for key in mine:
            np.testing.assert_array_equal(
                mine[key], np.concatenate([_per_entity(run(b))[key]
                                           for lv, b in amr if lv == level]))



@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name, run", [
    ("clip", lambda data, **k: td.clip(data, "p", 1.2, **k)),
    ("clip", lambda data, **k: td.clip(data, td.implicit.Plane((1.6, 1.1, 0.7),
                                                               (0.3, 1.0, 0.2)), **k)),
    ("isovolume", lambda data, **k: td.isovolume(data, "p", 0.9, 1.7, **k)),
    ("extract_surface", lambda data, **k: td.extract_surface(
        data, **k, **({"each_box": True} if isinstance(data, AMRDataSet) else {}))),
])
def test_cuts_of_a_hierarchy_make_the_boxes_cells(d, name, run):
    """``clip``, ``isovolume`` and ``extract_surface`` of a hierarchy, over its box set,
    make the cells box by box makes, refined cells left out, carrying the cell
    field as box by box does (up to the order of cells and points), by level too,
    each cell's level on request; each is on ``FILTERS``."""
    from tack.dataset.box_set import FILTERS

    assert name in FILTERS
    amr = hierarchy(d)
    whole = run(amr, fields=["c"])
    parts = [run(b, fields=["c"]) for b in _boxes(amr)]
    assert whole.num_cells == sum(p.num_cells for p in parts) > 0
    assert _cells_by_corners(whole, ["c"]) == _appended_cells(parts, ["c"])
    for level in range(amr.num_levels):
        mine = run(amr, fields=["c"], level=level, level_field=True)
        theirs = [run(b, fields=["c"]) for lv, b in amr if lv == level]
        assert _cells_by_corners(mine, ["c"]) == _appended_cells(theirs, ["c"])
        if mine.num_cells:
            assert set(mine.fields["level"].values.numpy().tolist()) == {level}


def _boundary_by_hand(amr, level=None):
    """The hierarchy's boundary faces, by brute force: each visible cell's faces whose
    neighbour is in no box of the cell's level or a coarser one, as sorted face
    centres (rounded)."""
    from tack.dataset.ghosts import Ghosts

    ratios = [np.asarray(r, np.int64) for r in amr.ratios]

    def covered(lv, q):
        for down in range(lv, -1, -1):
            for lo, hi in amr.boxes(down):
                if np.all(q >= lo) and np.all(q < hi):
                    return True
            if down:
                q = q // ratios[down - 1]
        return False

    out = []
    for lv, box in amr:
        if level is not None and lv != level:
            continue
        lo = next(np.asarray(b[0]) for b in amr.boxes(lv)
                  if np.all(np.asarray(b[0]) == np.asarray(box.topology.offset)))
        dims = np.asarray(box.topology.point_dims) - 1
        marks = box.ghosts.cells.numpy()
        x0 = np.asarray(box.geometry.values.origin_tuple if hasattr(
            box.geometry.values, "origin_tuple") else box.positions()[0])
        h = (box.positions()[-1] - box.positions()[0]) / dims
        for c in range(box.num_cells):
            if marks[c] & (Ghosts.REFINEDCELL | Ghosts.HIDDENCELL):
                continue
            ijk = np.array([c % dims[0], (c // dims[0]) % dims[1], c // (dims[0] * dims[1])])
            for a in range(3):
                for s in (-1, 1):
                    n = ijk.copy()
                    n[a] += s
                    if np.all(n >= 0) and np.all(n < dims):
                        if marks[n[0] + dims[0] * (n[1] + dims[1] * n[2])] & Ghosts.HIDDENCELL:
                            pass                        # hidden beside it: boundary
                        else:
                            continue
                    elif covered(lv, lo + n):
                        continue
                    centre = x0 + (ijk + 0.5) * h
                    centre[a] += 0.5 * s * h[a]
                    out.append(tuple(np.round(centre, 6)))
    return sorted(out)


def _face_centres(surface):
    x = surface.positions()
    offsets = surface.topology.offsets.numpy()
    rows = surface.topology.connectivity.numpy()
    return sorted(tuple(np.round(x[rows[offsets[f]:offsets[f + 1]]].mean(axis=0), 6))
                  for f in range(surface.num_cells))


def test_the_surface_of_a_hierarchy_is_its_boundary():
    """``extract_surface`` of a 3D hierarchy gives its boundary: each visible cell's
    faces whose cell beyond is in no box of its level or a coarser one, not those
    between siblings or around refined regions; ``each_box=True`` every box's own
    surface; ``level=`` that level's part of the boundary."""
    amr = hierarchy(3)
    surface = td.extract_surface(amr, fields=["c"])
    assert _face_centres(surface) == _boundary_by_hand(amr)
    boxes = td.extract_surface(amr, each_box=True)
    assert boxes.num_cells == sum(td.extract_surface(b).num_cells for b in _boxes(amr))
    assert boxes.num_cells > surface.num_cells
    for level in range(amr.num_levels):
        assert _face_centres(td.extract_surface(amr, level=level)) == \
            _boundary_by_hand(amr, level)
    # Each face carries its cell's value, as the boxes' surfaces do.
    assert surface.num_cells > 0 and list(surface.fields) == ["c"]
    whole = dict(_cells_by_corners(td.extract_surface(amr, fields=["c"], each_box=True),
                                   ["c"]))
    for corners, value in _cells_by_corners(surface, ["c"]):
        assert whole[corners] == value
    with pytest.raises(ValueError, match="each_box"):
        td.extract_surface(_boxes(amr)[0], each_box=True)


def test_a_box_set_keeps_its_joined_fields_while_the_boxes_hold_them():
    """A box set's joined fields and marks are kept on the hierarchy and taken again
    while every box holds the same field and values; a box given another field, or
    other marks, is seen at once."""
    amr = hierarchy(3)
    first = amr.box_set(["c"])
    again = amr.box_set(["c"])
    assert again.fields["c"].values is first.fields["c"].values
    assert again.ghosts.cells is first.ghosts.cells
    box = _boxes(amr)[1]
    old = box.fields["c"]
    box.fields["c"] = td.Field(old.space, tack.array(old.values.numpy() * 2), old.unit)
    changed = amr.box_set(["c"])
    np.testing.assert_array_equal(
        changed.fields["c"].values.numpy(),
        np.concatenate([b.fields["c"].values.numpy() for b in _boxes(amr)]))
    assert not np.array_equal(changed.fields["c"].values.numpy(),
                              first.fields["c"].values.numpy())
    marks = box.ghosts.cells.numpy().copy()
    marks[0] = 1
    box.ghosts = type(box.ghosts)(cells=tack.array(marks), points=box.ghosts.points)
    np.testing.assert_array_equal(
        amr.box_set(["c"]).ghosts.cells.numpy(),
        np.concatenate([b.ghosts.cells.numpy() for b in _boxes(amr)]))


@pytest.mark.parametrize("views", [True, False])
def test_a_kept_join_sees_writes_into_the_boxes_values(views):
    """A write into a box's values in place (a solver updating its arrays each step) is
    seen by the next box set: through the view, where the boxes' values are views of
    one buffer; else by their revisions, the copy made again (Jeff Lee's repro on
    #572: a hierarchy of separate arrays, threshold, a box's values filled with 7,
    threshold again)."""
    if views:
        amr = hierarchy(3)
    else:
        levels = [[_with_vectors(image(lo, cells, h)) for lo, cells in level]
                  for level, h in zip(SPECS[3], (1.0, 0.5, 0.25))]
        amr = AMRDataSet(levels, [2, 2])
        assert tack.arrays._joined_view([b.fields["c"].values for b in _boxes(amr)]) is None
    td.threshold(amr, "c", -1e30, 1e30)
    box = _boxes(amr)[1]
    box.fields["c"].values.fill(7.0)
    whole = td.threshold(amr, "c", 6.5, 7.5)
    alone = sum(td.threshold(b, "c", 6.5, 7.5).num_cells for b in _boxes(amr))
    assert whole.num_cells == alone > 0
    kept = amr.box_set(["c"])
    assert amr.box_set(["c"]).fields["c"].values is kept.fields["c"].values


@pytest.mark.parametrize("d", [2, 3])
def test_tetrahedralize_mask_and_subdivide_of_a_hierarchy(d):
    """``tetrahedralize`` of a hierarchy splits each box's hexahedra in 5 by their
    parity in the box's level, as each box alone does (the same tetrahedra, up to
    order); ``subdivide`` cuts each box's cells as the box does (new points in another
    order); ``mask`` and ``mask_points`` take every n-th cell or point of the box set,
    its boxes' end to end, not of each box. Each is on ``FILTERS``."""
    from tack.dataset.box_set import FILTERS

    amr = hierarchy(d)
    boxes = _boxes(amr)
    for name in ("tetrahedralize", "subdivide", "mask", "mask_points"):
        assert name in FILTERS
    if d == 3:
        whole = td.tetrahedralize(amr, fields=["c"], level_field=True)
        parts = [td.tetrahedralize(b, fields=["c"]) for b in boxes]
        assert whole.num_cells == sum(p.num_cells for p in parts) > 0
        assert _cells_by_corners(whole, ["c"]) == _appended_cells(parts, ["c"])
        for level in range(amr.num_levels):
            mine = td.tetrahedralize(amr, fields=["c"], level=level)
            assert _cells_by_corners(mine, ["c"]) == _appended_cells(
                [td.tetrahedralize(b, fields=["c"]) for lv, b in amr if lv == level], ["c"])
    whole = td.subdivide(amr, 2, fields=["c"])
    parts = [td.subdivide(b, 2, fields=["c"]) for b in boxes]
    assert whole.num_cells == sum(p.num_cells for p in parts) > 0
    assert _cells_by_corners(whole, ["c"]) == _appended_cells(parts, ["c"])
    data = amr.box_set(["c"])
    for f in (td.mask, td.mask_points):
        ours, theirs = f(amr, 3, fields=["c"]), f(data, 3, fields=["c"])
        assert ours.num_cells == theirs.num_cells > 0
        np.testing.assert_array_equal(ours.positions(), theirs.positions())


# -- review of #577: ghost layers, joined pieces, fields, devices -----------------------


def _two_boxes(d, n=3):
    """Two abutting boxes of ``n`` cells along each axis, one level, a point field
    ``f`` of a quadratic (its gradient changes from point to point)."""
    boxes = [image((0,) * d, (n,) * d, 1.0), image((n,) + (0,) * (d - 1), (n,) * d, 1.0)]
    for box in boxes:
        box.fields["f"] = td.Field(td.H1(box), tack.array(_quadratic(box.positions())))
    return amr_of([boxes])


def _quadratic(x):
    return (x[:, 0] ** 2 + x[:, 0] * x[:, 1] + 3 * x[:, 1] ** 2 + x[:, 2] ** 2).astype(np.float32)


@pytest.mark.parametrize("d", [2, 3])
def test_gradients_at_points_of_a_hierarchy_with_ghost_layers_are_one_grids(d):
    """With a ghost layer, a box's stored cells start below its own (its grown extent):
    the gradient at every point, ghost points too, is the one grid's at that position,
    as without the layer. Indexing the stored values from the box's own corner read
    other points (8 of 40 wrong in 2D, every one in 3D)."""
    amr = _two_boxes(d)
    whole = td.uniform_grid((7,) + (4,) * (d - 1))
    whole.fields["f"] = td.Field(td.H1(whole), tack.array(_quadratic(whole.positions())))
    expected = dict(zip(map(tuple, whole.world_positions().tolist()),
                        td.gradients(whole, "f", at="points").values.numpy().tolist()))
    for hierarchy in (amr, td.ghost_cells(amr, 1)):
        got = td.gradients(hierarchy, "f", at="points").values.numpy()
        where = np.concatenate([b.world_positions() for _, b in hierarchy])
        for x, g in zip(map(tuple, where.tolist()), got):
            np.testing.assert_allclose(g, expected[x], atol=1e-4, err_msg=str(x))


def _tetrahedra(data):
    x = data.world_positions()
    corners = data.topology.connectivity.numpy().reshape(-1, 4)
    return {tuple(sorted(map(tuple, np.round(x[c], 6).tolist()))) for c in corners}


def test_tetrahedra_of_a_hierarchy_with_ghost_layers_split_as_its_boxes():
    """A grown box's cells split by their parity in the level from its stored corner,
    as the box alone splits them: every tetrahedron is one of a box's own (the ghost
    layer's split from the owned corner flipped 180 of 360)."""
    amr = _two_boxes(3)
    for hierarchy in (amr, td.ghost_cells(amr, 1)):
        tets = _tetrahedra(td.tetrahedralize(hierarchy, fields=[]))
        alone = set().union(*(_tetrahedra(td.tetrahedralize(b, fields=[]))
                              for _, b in hierarchy))
        assert tets <= alone


def test_subdivided_boxes_keep_their_marks_and_places():
    """``subdivide`` of a hierarchy joins its boxes' results with their marks (a refined
    cell stays refined: a 2x2 root with a cell under a finer box measures 4, not 5)
    and each in its own place (a box at another origin is moved to the first's, not
    read under it)."""
    coarse = image((0, 0), (2, 2), 1.0)
    fine = image((2, 2), (2, 2), 0.5)
    amr = amr_of([[coarse], [fine]], [2])
    for steps in (1, 2):
        assert td.integrate(td.subdivide(amr, steps, fields=[])).measure == pytest.approx(4.0)
    first = image((0, 0, 0), (2, 2, 2), 1.0)
    second = image((2, 0, 0), (2, 2, 2), 1.0).rebased((2.0, 0.0, 0.0))
    joined = td.subdivide(amr_of([[first, second]]), 1, fields=[])
    np.testing.assert_allclose(joined.world_positions(), np.concatenate(
        [td.subdivide(b, 1, fields=[]).world_positions() for b in (first, second)]))
    assert joined.world_positions()[:, 0].max() == pytest.approx(4.0)


def test_mask_points_of_a_hierarchy_gives_each_vertex_its_level():
    """``mask_points(..., level_field=True)``: each vertex the level of its point's box
    (a cell field of the set is not carried to vertices, so it was lost)."""
    amr = hierarchy(3)
    out = td.mask_points(amr, 3, fields=[], level_field=True)
    levels = np.concatenate([np.full(b.num_points, lv) for lv, b in amr])[::3]
    assert out.fields["level"].values.numpy().tolist() == levels.tolist()


def test_field_selectors_of_a_hierarchy_are_as_a_datasets():
    """A field's name selects that field, as for a dataset (not its letters); a field
    of the boxes called ``level`` is carried as any other without ``level_field``,
    and with it refused, naming the clash."""
    amr = hierarchy(2)
    for run in (lambda h, f: td.subdivide(h, 1, fields=f), lambda h, f: td.mask(h, 2, fields=f),
                lambda h, f: td.mask_points(h, 2, fields=f)):
        assert list(run(amr, "p").fields) == list(run(amr, ["p"]).fields)
    levels = [[image(lo, cells, h) for lo, cells in level]
              for level, h in zip(SPECS[2], (1.0, 0.5, 0.25))]
    named = amr_of(levels, [2, 2])
    for _, box in named:
        box.fields["level"] = td.Field(td.Constant(box), tack.full((box.num_cells,), 7, tack.i32))
    out = td.subdivide(named, 1, fields=["level"])
    assert set(out.fields["level"].values.numpy().tolist()) == {7}
    for run in (lambda: td.subdivide(named, 1, fields=[], level_field=True),
                lambda: td.mask(named, 2, fields=[], level_field=True)):
        with pytest.raises(ValueError, match="'level'"):
            run()


def test_a_subdivided_hierarchys_levels_are_on_its_boxes_device():
    """``level_field``'s levels are made on each box's device, not the default one."""
    from test_global_ids import _SecondCPU

    from tack.runtime import dispatch

    second = dispatch.as_device(_SecondCPU())
    levels = [[image(lo, cells, h).to_device(second) for lo, cells in level]
              for level, h in zip(SPECS[2], (1.0, 0.5, 0.25))]
    out = td.subdivide(amr_of(levels, [2, 2]), 2, fields=[], level_field=True)
    assert out.fields["level"].values._device.memory_domain == ("cpu", 1)


@pytest.mark.parametrize("d", [2, 3])
def test_box_sets_of_boxes_at_other_origins_keep_their_places(d):
    """A box with an origin of its own is moved into the set's frame (its corner plus
    the two origins' difference, in double precision): ``mask``, ``mask_points`` and
    ``tetrahedralize`` give its cells where the box alone has them, not over the
    first box's."""
    first = image((0,) * d, (2,) * d, 1.0)
    second = image((2,) + (0,) * (d - 1), (2,) * d, 1.0).rebased((2.0, 0.0, 0.0))
    amr = amr_of([[first, second]])
    runs = [lambda x: td.mask(x, 1, fields=[]), lambda x: td.mask_points(x, 1, fields=[])]
    if d == 3:
        runs.append(lambda x: td.tetrahedralize(x, fields=[]))
    for run in runs:
        out = run(amr)
        assert out.world_positions()[:, 0].max() == pytest.approx(4.0)
        np.testing.assert_allclose(np.unique(out.world_positions(), axis=0), np.unique(
            np.concatenate([run(b).world_positions() for b in (first, second)]), axis=0))


def test_hierarchy_field_keys_are_kept_whole_and_read_once():
    """A field asked for by ``(name, space)`` -- a point and a cell field both ``p`` --
    is the one of that space; an iterator of fields is read once, not emptied by a
    first pass."""
    amr = hierarchy(2)
    for _, box in amr:
        box.fields[("p", td.Constant)] = td.Field(td.Constant(box), box.fields["c"].values)
    out = td.mask_points(amr, 1, fields=("p", td.H1))
    assert [k if isinstance(k, str) else k[0] for k in out.fields] == ["p"]
    assert td.mask(amr, 1, fields=iter(["c"])).fields.keys() == td.mask(amr, 1,
                                                                         fields=["c"]).fields.keys()
    assert "c" in td.mask(amr, 1, fields=iter(["c"])).fields


def test_a_level_field_added_after_the_box_set_is_refused_with_level_field():
    """The clash is checked against the boxes' fields when asked, not the fields they
    had when their box set was first made."""
    amr = hierarchy(2)
    amr.box_set([])
    for _, box in amr:
        box.fields["level"] = td.Field(td.Constant(box), tack.full((box.num_cells,), 77, tack.i32))
    assert set(td.mask(amr, 1, fields=["level"]).fields["level"].values.numpy().tolist()) == {77}
    with pytest.raises(ValueError, match="'level'"):
        td.mask(amr, 1, fields=["level"], level_field=True)
@pytest.mark.parametrize("d", [2, 3])
def test_integrate_of_a_hierarchy_counts_each_region_once(d):
    """``integrate`` of a hierarchy over its box set leaves refined cells out, as the
    box set masks them: each region counted once, at its finest level, so the
    measure is the root domain's; the same as the boxes integrated as pieces; by
    level too."""
    from tack.dataset.box_set import FILTERS

    assert "integrate" in FILTERS
    amr = hierarchy(d)
    ours = td.integrate(amr, ["c", "p", "v"])
    theirs = td.integrate(td.PartitionedDataSet(_boxes(amr)), ["c", "p", "v"])
    root = amr.levels[0]
    spans = [b.topology.point_dims for b in root]
    assert ours.measure == pytest.approx(sum(np.prod(np.asarray(s) - 1) for s in spans))
    assert ours.measure == pytest.approx(theirs.measure, rel=1e-12)
    for name in ("c", "p", "v"):
        np.testing.assert_allclose(ours.values[name], theirs.values[name], rtol=1e-5)
    for level in range(amr.num_levels):
        mine = td.integrate(amr, ["c"], level=level)
        alone = td.integrate(td.PartitionedDataSet([b for lv, b in amr if lv == level]), ["c"])
        assert mine.measure == pytest.approx(alone.measure, rel=1e-12)
        np.testing.assert_allclose(mine.values["c"], alone.values["c"], rtol=1e-5)


@pytest.mark.parametrize("d", [2, 3])
def test_extract_filters_of_a_hierarchy(d):
    """``extract_geometry`` and ``extract_points`` of a hierarchy, over its box set,
    give what each box gives (refined cells left out), up to order; ``extract_cells``
    takes the box set's cell ids. Each is on ``FILTERS``."""
    from tack.dataset.box_set import FILTERS

    amr = hierarchy(d)
    boxes = _boxes(amr)
    sphere = td.implicit.Sphere((2.0, 2.0, 0.5), 1.8)
    for name in ("extract_cells", "extract_points", "extract_geometry"):
        assert name in FILTERS
    for run in (lambda x, **k: td.extract_geometry(x, sphere, fields=["c"], **k),
                lambda x, **k: td.extract_geometry(x, sphere, boundary=True, fields=["c"], **k)):
        whole = run(amr)
        parts = [run(b) for b in boxes]
        assert whole.num_cells == sum(p.num_cells for p in parts) > 0
        assert _cells_by_corners(whole, ["c"]) == _appended_cells(parts, ["c"])
    whole = td.extract_points(amr, sphere, fields=["p"])
    parts = [td.extract_points(b, sphere, fields=["p"]) for b in boxes]
    assert whole.num_points == sum(p.num_points for p in parts) > 0
    np.testing.assert_array_equal(
        np.sort(whole.fields["p"].values.numpy()),
        np.sort(np.concatenate([p.fields["p"].values.numpy() for p in parts])))
    data = amr.box_set(["c"])
    ids = np.arange(0, data.num_cells, 7)
    ours = td.extract_cells(amr, ids, fields=["c"], level_field=True)
    theirs = td.extract_cells(data, ids, fields=["c"])
    assert ours.num_cells == theirs.num_cells > 0
    np.testing.assert_array_equal(ours.fields["c"].values.numpy(),
                                  theirs.fields["c"].values.numpy())
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("layers", [1, 2])
def test_a_grown_box_set_is_ghost_cells_boxes_end_to_end(d, layers):
    """``amr.box_set(layers=n)``, the box set of ``ghost_cells(amr, n)`` made as one
    dataset: its boxes' cells and points, positions, fields and marks, end to end,
    bit for bit."""
    amr = hierarchy(d)
    ours = amr.box_set(layers=layers)
    grown = [box for _, box in td.ghost_cells(amr, layers)]
    assert ours.num_cells == sum(b.num_cells for b in grown)
    assert ours.num_points == sum(b.num_points for b in grown)
    np.testing.assert_array_equal(ours.positions(),
                                  np.concatenate([b.positions() for b in grown]))
    for name in ("c", "p", "v"):
        np.testing.assert_array_equal(
            ours.fields[name].values.numpy(),
            np.concatenate([b.fields[name].values.numpy() for b in grown]))
    for kind in ("cells", "points"):
        np.testing.assert_array_equal(
            getattr(ours.ghosts, kind).numpy(),
            np.concatenate([getattr(b.ghosts, kind).numpy() for b in grown]))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name", ["p", "c", "v"])
@pytest.mark.parametrize("order, derivative", [(2, 1), (4, 1), (2, 2)])
def test_finite_differences_of_a_hierarchy_are_its_grown_boxes(d, name, order, derivative):
    """``finite_differences`` of a hierarchy: each box's own points (cells) as the box
    grown by ``ghost_cells`` (as many layers as the stencils reach) gives them, bit
    for bit, so stencils cross box faces instead of turning one-sided there; a field
    on the box set, by its own entities' order."""
    from tack.dataset.box_set import FILTERS

    assert "finite_differences" in FILTERS
    amr = hierarchy(d)
    ours = td.finite_differences(amr, name, order=order, derivative=derivative)
    points = name != "c"
    layers = order // 2
    grown = td.ghost_cells(amr, layers)
    expected = []
    for level in range(amr.num_levels):
        boxes = amr.boxes(level)
        for k, gbox in enumerate(grown.levels[level]):
            lo, hi = boxes[k]
            elo = grown._extents[level][k][0]
            theirs = td.finite_differences(gbox, name, order=order,
                                           derivative=derivative).values.numpy()
            extra = 1 if points else 0
            gdims = [n + extra if a < d else 1 for a, n in
                     enumerate(grown._extents[level][k][1] - elo)]
            odims = [n + extra if a < d else 1 for a, n in enumerate(hi - lo)]
            shift = [int(lo[a] - elo[a]) if a < d else 0 for a in range(3)]
            kk, jj, ii = np.meshgrid(*(np.arange(n) for n in odims[::-1]), indexing="ij")
            at = ((ii.reshape(-1) + shift[0]) + gdims[0] * ((jj.reshape(-1) + shift[1])
                                                            + gdims[1] * (kk.reshape(-1)
                                                                          + shift[2])))
            expected.append(theirs[at])
    np.testing.assert_array_equal(ours.values.numpy(), np.concatenate(expected))
    moved = amr.with_field("fd", ours)
    assert moved.box_set(["fd"]).fields["fd"].values.numpy().shape == ours.values.numpy().shape
