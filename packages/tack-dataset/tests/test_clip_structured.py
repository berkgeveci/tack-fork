# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""clip of hexahedra numbered along the axes (a structured grid's, a box set's), its
new points numbered by their edges' slots (``_clip_structured``): the general
path's output, array for array, in the same order."""

import importlib

import numpy as np
import pytest
from test_box_set import hierarchy

import tack
import tack.dataset as td

clip_module = importlib.import_module("tack.dataset.algorithms.clip")

pytestmark = pytest.mark.quick


@pytest.fixture(params=[None, 1], ids=["own-backend", "cut-cells-apart"], autouse=True)
def _split(request):
    """Each test both ways: cut cells written with the others (the CPU's way) and by
    a launch of their own (the GPUs')."""
    structured = importlib.import_module("tack.dataset.algorithms._clip_structured")
    structured._SPLIT = request.param
    yield
    structured._SPLIT = None


def _both(data, *args, **kwargs):
    ours = td.clip(data, *args, **kwargs)
    clip_module._STRUCTURED = False
    try:
        theirs = td.clip(data, *args, **kwargs)
    finally:
        clip_module._STRUCTURED = True
    return ours, theirs


def _same(ours, theirs):
    assert ours.num_cells == theirs.num_cells and ours.num_points == theirs.num_points
    for a, b in ((ours.positions(), theirs.positions()),
                 (ours.topology.types.numpy(), theirs.topology.types.numpy()),
                 (ours.topology.offsets.numpy(), theirs.topology.offsets.numpy()),
                 (ours.topology.connectivity.numpy(), theirs.topology.connectivity.numpy())):
        np.testing.assert_array_equal(a, b)
    assert ours.fields.keys() == theirs.fields.keys()
    for name in theirs.fields:
        np.testing.assert_array_equal(ours.fields[name].values.numpy(),
                                      theirs.fields[name].values.numpy())
    if theirs.ghosts is not None and theirs.ghosts.cells is not None:
        np.testing.assert_array_equal(ours.ghosts.cells.numpy(), theirs.ghosts.cells.numpy())


def _grid(kind):
    if kind == "image":
        data = td.uniform_grid((9, 7, 6), origin=(0.1, -0.2, 0.3), spacing=(0.5, 0.75, 0.4))
    elif kind == "curvilinear":
        image = td.uniform_grid((8, 7, 6), spacing=(0.5, 0.5, 0.5))
        x = image.positions()
        x = x + 0.07 * np.sin(3.0 * x[:, [1, 2, 0]])
        data = td.DataSet(td.StructuredTopology((8, 7, 6)), tack.array(
            x.astype(np.float32), tack.vec3()))
    else:
        data = td.wavelet(6)
    x = data.positions().astype(np.float64)
    data.fields["s"] = td.Field(td.H1(data), tack.array(
        (np.sin(x[:, 0]) + x[:, 1] * x[:, 2]).astype(np.float32)))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(
        np.arange(data.num_cells, dtype=np.float32)))
    return data


@pytest.mark.parametrize("kind", ["image", "curvilinear", "wavelet"])
@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("exact", [True, False])
def test_a_structured_grids_clip_is_the_general_paths(kind, inside, exact):
    data = _grid(kind)
    value = float(np.median(data.fields["s"].values.numpy()))
    ours, theirs = _both(data, "s", value, inside=inside, exact=exact)
    assert ours.num_cells > 0
    _same(ours, theirs)


def test_values_at_the_value_and_nan_and_hidden_cells_alike():
    """Points exactly at the value (snapped cell by cell), NaN values, hidden and
    refined cells, and an implicit function: the general path's output."""
    data = _grid("image")
    s = data.fields["s"].values.numpy().copy()
    s[::7] = 0.5                     # exactly at the value
    s[5] = np.nan
    data.fields["s"] = td.Field(td.H1(data), tack.array(s))
    rng = np.random.default_rng(3)
    marks = np.zeros(data.num_cells, np.uint8)
    marks[rng.random(data.num_cells) < 0.2] = td.Ghosts.HIDDENCELL
    marks[rng.random(data.num_cells) < 0.2] |= td.Ghosts.REFINEDCELL
    data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8))
    for args in (("s", 0.5), (td.implicit.Sphere((2.0, 2.0, 1.0), 1.7), 0.0)):
        _same(*_both(data, *args))


@pytest.mark.parametrize("d", [3])
def test_a_box_sets_clip_is_the_general_paths(d):
    data = hierarchy(d).box_set(["p", "c"])
    for value in (0.9, 1.6, 2.5):
        ours, theirs = _both(data, "p", value, fields=["c"])
        assert ours.num_cells > 0
        _same(ours, theirs)
    _same(*_both(data, "p", 1.6, inside=True))


def _plane(kind):
    if kind == "image":
        data = td.uniform_grid((11, 8), origin=(0.1, -0.2), spacing=(0.5, 0.75))
    else:
        image = td.uniform_grid((9, 7), spacing=(0.5, 0.5))
        x = image.positions()
        x = x + 0.07 * np.sin(3.0 * x[:, [1, 0, 2]])
        x[:, 2] = 0.0
        data = td.DataSet(td.StructuredTopology((9, 7)), tack.array(
            x.astype(np.float32), tack.vec3()))
    x = data.positions().astype(np.float64)
    data.fields["s"] = td.Field(td.H1(data), tack.array(
        (np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 0]).astype(np.float32)))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(
        np.arange(data.num_cells, dtype=np.float32)))
    return data


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
@pytest.mark.parametrize("inside", [False, True])
def test_a_2d_grids_clip_is_the_general_paths(kind, inside, monkeypatch):
    """Quads take the structured path too (a point's slots itself, +x, +y), their cut
    cells written with the others on every backend: the general path's output, with
    hidden cells and values at the value among them."""
    structured = importlib.import_module("tack.dataset.algorithms._clip_structured")
    taken = []
    original = structured.clip_structured
    monkeypatch.setattr(structured, "clip_structured",
                        lambda *a, **k: taken.append(1) or original(*a, **k))
    data = _plane(kind)
    s = data.fields["s"].values.numpy().copy()
    value = float(np.median(s))
    s[::5] = value
    data.fields["s"] = td.Field(td.H1(data), tack.array(s))
    marks = np.zeros(data.num_cells, np.uint8)
    marks[::7] = td.Ghosts.HIDDENCELL
    data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8))
    ours, theirs = _both(data, "s", value, inside=inside)
    assert taken and ours.num_cells > 0
    _same(ours, theirs)


def test_a_2d_box_sets_clip_is_the_general_paths():
    data = hierarchy(2).box_set(["p", "c"])
    for value in (0.9, 1.6, 2.5):
        ours, theirs = _both(data, "p", value, fields=["c"])
        assert ours.num_cells > 0
        _same(ours, theirs)
