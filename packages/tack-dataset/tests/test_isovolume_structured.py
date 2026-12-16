# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""isovolume of hexahedra and quads numbered along the axes (a structured grid's, a
box set's) in one pass (``_isovolume_structured``): the two clips' output, cell for
cell and point for point, their fields and marks bit for bit, in another order."""

import importlib

import numpy as np
import pytest
from test_box_set import hierarchy
from test_clip_structured import _grid, _plane

import tack
import tack.dataset as td

isovolume_module = importlib.import_module("tack.dataset.algorithms.isovolume")
one_pass = importlib.import_module("tack.dataset.algorithms._isovolume_structured")

pytestmark = pytest.mark.quick


@pytest.fixture(params=[0, 1], ids=["cells-together", "cut-cells-apart"], autouse=True)
def _split(request, monkeypatch):
    """Each test both ways: cut cells written with the others (the CPU's way) and by
    a launch of their own (the GPUs')."""
    structured = importlib.import_module("tack.dataset.algorithms._clip_structured")
    monkeypatch.setattr(structured, "_SPLIT", request.param)


@pytest.fixture(params=[True, False], ids=["keyed", "gathered"], autouse=True)
def _keyed(request, monkeypatch):
    """Each test both ways: the slots mode-2 cells use numbered by sorting their keys
    (few such cells) and by a second gather at every point (many)."""
    monkeypatch.setattr(one_pass, "_KEYED", request.param)


def _both(data, *args, **kwargs):
    """The one pass's isovolume and the two clips', and whether the one pass ran and
    whether its second stage did."""
    ran = {"one": 0, "second": 0}
    with pytest.MonkeyPatch.context() as patch:
        whole, second = one_pass.isovolume_structured, one_pass._second_stage
        patch.setattr(one_pass, "isovolume_structured",
                      lambda *a, **k: ran.__setitem__("one", 1) or whole(*a, **k))
        patch.setattr(one_pass, "_second_stage",
                      lambda *a, **k: ran.__setitem__("second", 1) or second(*a, **k))
        ours = td.isovolume(data, *args, **kwargs)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(isovolume_module, "_ONE_PASS", False)
        theirs = td.isovolume(data, *args, **kwargs)
    return ours, theirs, ran


def _bits(values):
    values = np.ascontiguousarray(values)
    width = int(np.prod(values.shape[1:])) * values.dtype.itemsize
    return values.view(np.uint8).reshape(len(values), width)


def _records(data):
    """Each cell as a record of bytes: its type, its points' positions in its order,
    its point fields there, its cell fields and ghost mark; sorted. Every point a
    cell uses is checked too."""
    t = data.topology
    types = t.types.numpy()
    offsets = t.offsets.numpy().astype(np.int64)
    connectivity = t.connectivity.numpy().astype(np.int64)
    used = np.zeros(data.num_points, bool)
    used[connectivity] = True
    assert used.all(), "a point no cell uses"
    point_parts = [_bits(data.positions())]
    cell_parts = [types.reshape(-1, 1).view(np.uint8)]
    for name in sorted(data.fields, key=str):
        field = data.fields[name]
        for f in (field, field.gradient) if field.gradient is not None else (field,):
            on_points = isinstance(f.space, td.H1) or getattr(f.space, "on", None) == "points"
            (point_parts if on_points else cell_parts).append(_bits(f.values.numpy()))
    if data.ghosts is not None and data.ghosts.points is not None:
        point_parts.append(_bits(data.ghosts.points.numpy()))
    if data.ghosts is not None and data.ghosts.cells is not None:
        cell_parts.append(_bits(data.ghosts.cells.numpy().reshape(-1, 1)))
    points = np.concatenate(point_parts, axis=1)
    cells = np.concatenate(cell_parts, axis=1)
    return sorted(cells[c].tobytes() + points[connectivity[offsets[c]:offsets[c + 1]]].tobytes()
                  for c in range(types.shape[0]))


def _same(ours, theirs):
    assert ours.num_cells == theirs.num_cells and ours.num_points == theirs.num_points
    assert ours.fields.keys() == theirs.fields.keys()
    assert _records(ours) == _records(theirs)


@pytest.mark.parametrize("kind", ["image", "rectilinear", "curvilinear", "wavelet"])
@pytest.mark.parametrize("width", [0.5, 0.02])
def test_a_structured_grids_isovolume_is_the_two_clips(kind, width):
    """A wide range, which most cells see one end of, and a narrow one, which many
    cross whole within a cell (the second stage's)."""
    data = _grid(kind)
    s = data.fields["s"].values.numpy()
    lo = float(np.quantile(s, 0.4))
    hi = lo + width * float(s.max() - s.min())
    ours, theirs, ran = _both(data, "s", lo, hi)
    assert ran["one"] and ours.num_cells > 0
    if width < 0.1:
        assert ran["second"]
    _same(ours, theirs)


def test_values_at_the_ends_nan_hidden_cells_and_implicit_functions_alike():
    """Points exactly at either end (snapped cell by cell), within the upper end's
    margin, NaN values, hidden and refined cells, an implicit function, and a field
    given as a Field: the two clips' output."""
    data = _grid("image")
    s = data.fields["s"].values.numpy().copy()
    lo, hi = 0.3, 0.9
    s[::7] = lo
    s[3::11] = hi
    s[5::13] = np.float32(hi) * np.float32(1 - 1e-7)        # within the margin below hi
    s[17] = np.nan
    data.fields["s"] = td.Field(td.H1(data), tack.array(s))
    rng = np.random.default_rng(3)
    marks = np.zeros(data.num_cells, np.uint8)
    marks[rng.random(data.num_cells) < 0.2] = td.Ghosts.HIDDENCELL
    marks[rng.random(data.num_cells) < 0.2] |= td.Ghosts.REFINEDCELL
    data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8))
    for args in (("s", lo, hi), (td.implicit.Sphere((2.0, 2.0, 1.0), 1.7), -0.5, 0.5),
                 (td.Field(td.H1(data), tack.array(s * 2)), 2 * lo, 2 * hi)):
        ours, theirs, ran = _both(data, *args)
        assert ran["one"]
        _same(ours, theirs)
    # Fields carried as asked, the range's field among them or not.
    for fields in ([], ["c"]):
        _same(*_both(data, "s", lo, hi, fields=fields)[:2])


def test_random_values_cross_the_whole_range_in_most_cells():
    """Values with no smoothness: most cells reach below the range and above it, so
    most of the output is the second stage's, its crossings on grid edges joined to
    the slots of the cells each side."""
    data = td.uniform_grid((12, 10, 9))
    rng = np.random.default_rng(0)
    data.fields["s"] = td.Field(td.H1(data), tack.array(rng.random(data.num_points)))
    for lo, hi in ((0.45, 0.55), (0.2, 0.8), (0.49, 0.5)):
        ours, theirs, ran = _both(data, "s", lo, hi)
        assert ran["second"]
        _same(ours, theirs)


@pytest.mark.parametrize("d", [2, 3])
def test_a_box_sets_isovolume_is_the_two_clips(d):
    data = hierarchy(d).box_set(["p", "c"])
    for lo, hi in ((0.9, 1.6), (1.6, 1.65), (0.5, 2.5)):
        ours, theirs, ran = _both(data, "p", lo, hi, fields=["c"])
        assert ran["one"] and ours.num_cells > 0
        _same(ours, theirs)


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_a_2d_grids_isovolume_is_the_two_clips(kind):
    data = _plane(kind)
    s = data.fields["s"].values.numpy()
    lo, hi = (float(np.quantile(s, q)) for q in (0.3, 0.6))
    ours, theirs, ran = _both(data, "s", lo, hi)
    assert ran["one"] and ours.num_cells > 0
    _same(ours, theirs)


def test_cells_the_one_pass_does_not_take_are_clipped_twice():
    """Cells that are not numbered along the axes take the two clips."""
    grid = _grid("image")
    data = td.extract_cells(grid, np.arange(0, grid.num_cells, 2))
    called = []
    with pytest.MonkeyPatch.context() as patch:
        second = one_pass._second_stage
        patch.setattr(one_pass, "_second_stage",
                      lambda *a, **k: called.append(1) or second(*a, **k))
        out = td.isovolume(data, "s", 0.3, 0.9)
    assert out.num_cells > 0 and not called


def test_narrow_band_at_a_large_offset():
    data = td.uniform_grid((5, 4, 3))
    rng = np.random.default_rng(573)
    values = (1e8 + 8 * rng.integers(-3, 3, data.num_points)).astype(np.float32)
    data.fields["s"] = td.Field(td.H1(data), tack.array(values))
    _same(*_both(data, "s", 1e8 - 8, 1e8 + 8)[:2])


def test_second_stage_carries_attached_gradient_and_point_ownership():
    data = td.uniform_grid((5, 4, 3))
    rng = np.random.default_rng(573)
    space = td.H1(data)
    values = tack.array(rng.uniform(-1, 1, data.num_points).astype(np.float32))
    grad = tack.empty((data.num_points,), tack.vec3(tack.f32))
    tack.copyto(grad, rng.random((data.num_points, 3)).astype(np.float32))
    data.fields["s"] = td.Field(space, values, gradient=td.Field(space, grad))
    ours, theirs, ran = _both(data, "s", -0.15, 0.18)
    assert ran["second"]
    _same(ours, theirs)
    data.ghosts = td.Ghosts(points=tack.array(rng.integers(0, 2, data.num_points, dtype=np.uint8)),
                            cells=tack.array(rng.integers(0, 2, data.num_cells, dtype=np.uint8)))
    _same(*_both(data, "s", -0.15, 0.18)[:2])


def test_integer_range_field_survives_until_the_second_clip():
    data = td.uniform_grid((5, 4, 3))
    rng = np.random.default_rng(573)
    labels = rng.integers(0, 10, data.num_points, dtype=np.int32)
    data.fields["label"] = td.Field(td.H1(data), tack.array(labels))
    # A user field can already have the internal scalar's usual name.
    name = isovolume_module._RANGE
    data.fields[name] = td.Field(td.H1(data), tack.array(labels.astype(np.float32) + 20))
    result, reference, ran = _both(data, "label", 2.5, 5.5, fields=["label", name])
    assert ran["second"] and list(result.fields) == [name]
    _same(result, reference)
    scalar = td.Field(td.H1(data), tack.array(labels.astype(np.float32)))
    _same(result, td.isovolume(data, scalar, 2.5, 5.5, fields=[name]))


def test_joined_connectivity_can_need_wider_ids(monkeypatch):
    from tack.dataset import ids

    data = td.uniform_grid((5, 4, 3))
    rng = np.random.default_rng(573)
    data.fields["s"] = td.Field(td.H1(data), tack.array(rng.random(data.num_points)))
    # One clip fits this limit. The second can split its pieces again.
    monkeypatch.setattr(ids, "LIMIT", 2000)
    ours, theirs, ran = _both(data, "s", 0.45, 0.55)
    assert ran["second"] and ours.id_dtype == tack.i64
    _same(ours, theirs)


def test_f64_positions_and_an_f32_field_decide_each_end_alike():
    """Positions in f64 and the range field in f32, with points at exactly
    f32(lo), which is below lo itself: the cell pass, whose kernel has no f64
    array, compares f32(lo) and counts such a point at least lo; a slot kernel
    takes the positions, so a Python lo there would be f64 and put the point below
    it, its crossing at the lower end where the upper end's clip cut the edge.

    A narrow range, so that every point at f32(lo) is a corner of a cell the
    range crosses. With a wide one, a point at the value whose neighbours are all
    below it is kept by clip, used by no cell (#674), and the second of two clips
    drops it where the one pass keeps it."""
    lo, hi = 0.9, 0.95
    image = td.uniform_grid((8, 7, 6), spacing=(0.5, 0.5, 0.5))
    x = image.positions().astype(np.float64)
    x = x + 0.07 * np.sin(3.0 * x[:, [1, 2, 0]])
    data = td.DataSet(td.StructuredTopology((8, 7, 6)), tack.array(x, tack.vec3(tack.f64)))
    s = (np.sin(x[:, 0]) + x[:, 1] * x[:, 2]).astype(np.float32)
    s[::5] = np.float32(lo)
    assert float(np.float32(lo)) < lo
    data.fields["s"] = td.Field(td.H1(data), tack.array(s))
    ours, theirs, ran = _both(data, "s", lo, hi)
    assert ran["one"] and ours.num_cells > 0
    _same(ours, theirs)
