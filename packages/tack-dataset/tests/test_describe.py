# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What ``print`` shows of datasets, topologies and pieces (``dataset/_describe.py``):
VTK's ``PrintSelf`` style, ``Key: value`` lines indented two spaces a level, while
``repr`` stays one line. Every kind of dataset prints."""

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import _describe

pytestmark = pytest.mark.quick


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


def _grid():
    grid = td.uniform_grid((4, 4, 4), spacing=(0.5, 0.5, 0.5), dtype=tack.f64)
    grid.fields["s"] = td.Field(td.H1(grid), tack.arange(64, dtype=tack.f64))
    return grid


def _lines(obj):
    """``str(obj)``'s lines, checked for the indentation every description has."""
    text = str(obj)
    lines = text.split("\n")
    assert lines[0] == type(obj).__name__
    for line in lines[1:]:
        depth = len(line) - len(line.lstrip(" "))
        assert depth >= 2 and depth % 2 == 0, line
        assert ": " in line or line.rstrip().endswith(":") or "more partitions" in line, line
    return lines


def test_a_higher_order_dataset():
    data = td.extract_cells(_grid(), np.arange(27))
    data.fields["u"] = td.project(data, "s", td.H1(data, order=3))
    data.fields["v"] = td.project(data, "s", td.L2(data, order=2))
    data.time, data.time_unit = 1.5, "s"
    data.origin = (10.0, 0.0, 0.0)
    lines = _lines(data)
    assert lines[1:5] == ["  Cells: 27", "  Points: 64", "  Device: cpu",
                          "  Topology: UnstructuredTopology"]
    assert "    Cell Types: 27 Hexahedron" in lines
    assert "  Geometry: H1(order=1), 64 x vec(3, f64), stored" in lines
    assert "  Origin: (10, 0, 0)" in lines
    assert "  Time: 1.5 s" in lines
    assert "  Fields: 3" in lines
    assert "    u: H1(order=3, basis='gauss_lobatto'), 1000 x f64, stored" in lines
    assert "    v: L2(order=2), 729 x f64, stored" in lines
    assert lines[-2:] == ["  Ghosts: none", "  Global Ids: none"]
    assert repr(data) == "DataSet(27 cells, 64 points, fields: s, u, v)"


def test_a_structured_grid():
    lines = _lines(_grid())
    assert "    Point Dimensions: (4, 4, 4)" in lines
    assert "    Cell Types: 27 Hexahedron" in lines
    geometry = next(line for line in lines if line.startswith("  Geometry:"))
    assert "implicit" in geometry
    assert not any(line.startswith(("  Origin", "  Time")) for line in lines)


def test_mixed_cells_are_counted_by_type():
    # Counted by one histogram before the cells are grouped, and from the groups after:
    # the same either way.
    pieces = td.clip(td.tetrahedralize(_grid()), "s", 30.0)
    data = td.extract_cells(td.tetrahedralize(_grid()), np.arange(0, 135, 2))
    mixed = td.DataSet(td.UnstructuredTopology(
        np.array([10, 12], np.uint8), np.array([0, 4, 12]),
        np.array([0, 1, 2, 4, 0, 1, 3, 2, 4, 5, 7, 6])), np.zeros((8, 3)))
    before = str(mixed.topology)
    mixed.topology.groups()
    assert str(mixed.topology) == before
    assert "  Cell Types: 1 Tetra, 1 Hexahedron" in before.split("\n")
    _lines(pieces)
    _lines(data)


def test_sets_ghosts_and_global_ids():
    grid = _grid()
    pieces = td.split(grid, (2, 1, 1), ghost_layers=1)
    piece = td.generate_global_ids(pieces)[0]
    piece.sets["low"] = td.Set(piece, "cells", np.array([0, 1, 2]))
    lines = _lines(piece)
    assert "  Sets: 1" in lines and "    low: 3 cells" in lines
    assert "  Ghosts: cells and points marked" in lines
    assert "  Global Ids: cells and points numbered" in lines
    # What a filter lost is said under the marks, kind by kind.
    out = td.DataSet(piece.topology, piece.geometry)
    td.drop_marks(piece, out, reason="made on shared edges", cells_kept=True)
    lines = _lines(out)
    assert lines[-3:-1] == ["  Ghosts: none", "    Lost Point Marks: made on shared edges"]
    td.drop_marks(piece, out)
    assert "    Lost Cell Marks: no reason given" in _lines(out)


def test_pieces():
    pieces = td.split(_grid(), (2, 1, 1))
    lines = _lines(pieces)
    assert lines[1:4] == ["  Partitions: 2", "  Cells: 27", "  Points: 80"]
    assert "  Partition 0: DataSet" in lines and "    Cells: 9" in lines
    many = td.PartitionedDataSet(list(td.split(_grid(), (3, 3, 1))))
    lines = _lines(many)
    assert sum(line.startswith("  Partition ") for line in lines) == _describe.MAX_PIECES
    assert lines[-1] == f"  ... {9 - _describe.MAX_PIECES} more partitions"
    assert repr(many) == "PartitionedDataSet(9 partitions, 27 cells)"


def test_cells_without_reference_elements():
    grid = _grid()
    for data in (td.as_polyhedra(grid), td.as_polygons(td.extract_surface(grid))):
        lines = _lines(data)
        assert any(line.startswith("    Cell Types: ") for line in lines)
    seeds = np.array([[0.1, 0.1, 0.1], [0.2, 0.3, 0.1]])
    grid.fields["v"] = td.Field(td.H1(grid), tack.full((64,), 1.0, tack.vec3(tack.f64)))
    lines = _lines(td.streamlines(grid, "v", seeds, 0.1, 5))
    assert "    Cell Types: 2 Polyline" in lines


def test_a_topology_alone():
    topology = td.tetrahedralize(_grid()).topology
    assert repr(topology) == "UnstructuredTopology(135 cells, 64 points)"
    assert _lines(topology)[1:4] == ["  Cells: 135", "  Points: 64", "  Cell Types: 135 Tetra"]
