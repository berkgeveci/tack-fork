# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for tack.interop.fides on the tack layout: a Fides schema body with
``geometry``, ``cells`` and ``fields`` (Fides' ``docs/dev/tack-layout.md``).

Each test hands Fides a producer's Conduit node, reads it with
``tack.interop.fides.Reader`` and checks the Tack dataset: a uniform grid's
implicit points and grid cells, VTK's mixed cells, cell blocks against the same
mesh built mixed (the twin), a curved geometry, and an ``L2`` field at the
producer's own nodes. Arrays must be the producer's memory where nothing converts
them.
"""

import json

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import bases, shapes
from tack.runtime.dispatch import env_flag

try:
    import conduit
    import fides  # noqa: F401

    from tack.interop import fides as tf
except ImportError:
    if env_flag("TACK_REQUIRE_FIDES"):
        raise
    tf = None

H1 = {"family": "H1", "order": 1}
L2_0 = {"family": "L2", "order": 0}


class _Data:
    """A producer's Conduit node in the layout of Fides' Conduit data source; its arrays
    are set_external on memory kept here."""

    def __init__(self):
        self.node = conduit.Node()
        self.arrays = {}

    def variable(self, name, *blocks):
        blocks = [np.ascontiguousarray(b) for b in blocks]
        self.arrays[name] = blocks
        base = "variables/" + name
        if len(blocks) == 1:
            self.node[base + "/shape"] = np.array(blocks[0].shape, dtype=np.int64)
            self.node[base + "/data"].set_external(blocks[0].reshape(-1))
        else:
            for b in blocks:
                entry = self.node.fetch(base + "/blocks").append()
                entry["shape"] = np.array(b.shape, dtype=np.int64)
                entry["data"].set_external(b.reshape(-1))
        return name


def _read(body, data):
    schema = {"mesh": dict({"data_sources": [{"name": "source", "type": "conduit"}]}, **body)}
    reader = tf.Reader(json.dumps(schema), sources={"source": data.node})
    return reader.read()


def _supported():
    """Whether the installed Fides reads the tack layout."""
    if tf is None:
        return False
    data = _Data()
    data.variable("p", np.zeros((1, 3)))
    try:
        _read({"geometry": {"space": H1, "values": "p"}, "cells": [], "fields": []}, data)
    except RuntimeError as error:
        if "Schema body must contain" in str(error):
            return False
        raise
    return True


pytestmark = pytest.mark.skipif(not _supported(), reason="needs Fides with the tack layout")


def _host(array):
    return np.asarray(tack.arrays.to_host(array))


def test_uniform_grid_reads_as_implicit_points_and_grid_cells():
    """Two partitions of one image stacked along z: the points stay implicit, each
    partition's origin from the whole grid's and its start."""
    from tack.arrays import UniformCoordinates

    d = _Data()
    d.variable("dims", np.array([3, 3, 3]), np.array([3, 3, 3]))
    d.variable("start", np.array([0, 0, 0]), np.array([0, 0, 2]))
    d.variable("origin", np.array([1.0, 2.0, 3.0]))
    d.variable("spacing", np.array([0.5, 0.5, 0.5]))
    d.variable("density", np.arange(27.0), np.arange(27.0) + 100)
    d.variable("pressure", np.arange(8.0), np.arange(8.0) + 10)
    body = {
        "geometry": {"space": H1, "values": {"kind": "uniform", "dims": "dims",
                                             "origin": "origin", "spacing": "spacing",
                                             "start": "start"}},
        "cells": [{"shape": "hexahedron", "structured": {"dims": "dims", "start": "start"}}],
        "fields": [{"name": "density", "space": H1, "values": "density"},
                   {"name": "pressure", "space": L2_0, "values": "pressure"}],
    }
    pds = _read(body, d)
    assert len(pds) == 2
    second = pds[1]
    assert isinstance(second.geometry.values, UniformCoordinates)
    np.testing.assert_allclose(second.positions()[0], [1.0, 2.0, 4.0])
    assert second.num_cells == 8
    assert isinstance(second.fields["density"].space, td.H1)
    assert isinstance(second.fields["pressure"].space, td.Constant)
    np.testing.assert_array_equal(_host(second.fields["pressure"].values), np.arange(8.0) + 10)
    np.testing.assert_allclose(td.integrate(second).measure, 1.0, rtol=1e-12)  # 1 x 1 x 1


def test_mixed_cells():
    d = _Data()
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]], float)
    d.variable("points", points)
    d.variable("types", np.array([10, 10], np.uint8))
    d.variable("offsets", np.array([0, 4, 8], np.int64))
    d.variable("conn", np.array([0, 1, 2, 4, 0, 2, 3, 4], np.int64))
    d.variable("t", np.arange(5.0))
    body = {
        "geometry": {"space": H1, "values": "points"},
        "cells": [{"shape": "mixed", "cell_types": "types", "offsets": "offsets",
                   "connectivity": "conn"}],
        "fields": [{"name": "t", "space": H1, "units": "K", "values": "t"}],
    }
    data = _read(body, d)[0]
    assert data.num_cells == 2
    np.testing.assert_array_equal(_host(data.topology.connectivity), d.arrays["conn"][0])
    assert data.fields["t"].unit is not None


def test_point_and_cell_ghosts_and_global_ids():
    """The geometry's ghosts and global ids are the points'; a cell entry's its cells'.
    A hidden point hides the cells it is a corner of."""
    d = _Data()
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]], float)
    d.variable("points", points)
    d.variable("types", np.array([10, 10], np.uint8))
    d.variable("offsets", np.array([0, 4, 8], np.int64))
    d.variable("conn", np.array([0, 1, 2, 4, 0, 2, 3, 4], np.int64))
    d.variable("point_ghosts", np.array([0, 0, 0, 1, 0], np.uint8))      # point 3 a duplicate
    d.variable("point_ids", np.arange(5, dtype=np.int32) + 10)          # i32: converted
    d.variable("cell_ids", np.array([7, 8], np.int64))
    body = {
        "geometry": {"space": H1, "values": "points", "ghosts": "point_ghosts",
                     "global_ids": "point_ids"},
        "cells": [{"shape": "mixed", "cell_types": "types", "offsets": "offsets",
                   "connectivity": "conn", "global_ids": "cell_ids"}],
        "fields": [],
    }
    data = _read(body, d)[0]
    np.testing.assert_array_equal(_host(data.ghosts.points), [0, 0, 0, 1, 0])
    assert data.ghosts.cells is None
    assert data.ghosts.points._buffer.address == d.arrays["point_ghosts"][0].ctypes.data
    np.testing.assert_array_equal(_host(data.global_ids.points), np.arange(5) + 10)
    np.testing.assert_array_equal(_host(data.global_ids.cells), [7, 8])

    # A hidden point (HIDDENPOINT) hides the second tetrahedron, whose corner it is.
    d.variable("hidden", np.array([0, 0, 0, td.Ghosts.HIDDENPOINT, 0], np.uint8))
    body["geometry"]["ghosts"] = "hidden"
    body["geometry"]["global_ids"] = {"kind": "counting", "start": 10, "dtype": "int64"}
    data = _read(body, d)[0]
    np.testing.assert_array_equal(_host(data.ghosts.cells), [0, td.Ghosts.HIDDENCELL])
    np.testing.assert_array_equal(_host(data.global_ids.points), np.arange(5) + 10)


def test_a_group_of_datasets_named_in_the_data():
    """Fides' dataset groups: particle species named in the data, each one's
    entry a template; the reader gives a dict by name of datasets without cells."""
    d = _Data()
    for name, n, k in (("electrons", 3, 1.0), ("ions", 2, 2.0)):
        d.variable(f"{name}/position", np.full((n, 3), k))
        d.variable(f"{name}/weight", np.arange(float(n)) + k)
    d.node["fides/species"] = ["electrons", "ions"]
    schema = {"run": {"data_sources": [{"name": "source", "type": "conduit"}], "datasets": [
        {"name": "species", "names": {"attribute": "fides/species"}, "each": {"data_set": {
            "geometry": {"space": H1, "values": "{dataset}/position"},
            "cells": [],
            "fields": [{"name": "weight", "space": {"family": "points"},
                        "values": "{dataset}/weight"}]}}}]}}
    try:
        out = tf.Reader(json.dumps(schema), sources={"source": d.node}).read()
    except RuntimeError as error:
        if "array, a group" not in str(error) and "must be an array" not in str(error):
            raise
        pytest.skip("needs Fides with dataset groups")
    assert list(out) == ["electrons", "ions"]
    ions = out["ions"][0]                       # its one partition
    assert ions.num_points == 2 and ions.num_cells == 0
    np.testing.assert_array_equal(_host(ions.fields["weight"].values), [2.0, 3.0])


def _amr_body(d):
    """Fides' AMR test hierarchy: two levels over two blocks (writing ranks), block 0
    a level-0 box and the level-1 box refining part of it, block 1 a second level-0
    box; density on cells, phi on points, velocity blocked (AMReX's layout)."""
    d.variable("domain_dims", np.array([5, 5, 5]))
    d.variable("origin", np.array([1.0, 2.0, 3.0]))
    d.variable("dx0", np.ones(3))
    d.variable("ratios", np.array([2]))
    d.variable("box_lo", np.array([[0, 0, 0], [0, 0, 0]]), np.array([[0, 0, 2]]))
    d.variable("box_hi", np.array([[3, 3, 1], [3, 3, 3]]), np.array([[3, 3, 3]]))
    d.variable("box_level", np.array([0, 1]), np.array([0]))
    d.variable("density", np.arange(96.0), np.arange(32.0) + 1000)
    d.variable("phi", np.arange(200.0), np.arange(75.0))
    d.variable("velocity", np.arange(3 * 96.0), np.arange(3 * 32.0))
    return {
        "geometry": {"space": H1, "values": {"kind": "uniform", "dims": "domain_dims",
                                             "origin": "origin", "spacing": "dx0"}},
        "cells": [{"shape": "hexahedron",
                   "boxes": {"lo": "box_lo", "hi": "box_hi", "level": "box_level"}}],
        "hierarchy": {"kind": "amr", "ratios": "ratios"},
        "fields": [
            {"name": "density", "space": L2_0, "values": "density"},
            {"name": "phi", "space": H1, "values": "phi"},
            {"name": "velocity", "space": L2_0, "components": 3,
             "component_layout": "blocked", "values": "velocity"}],
    }


def test_amr_hierarchy():
    """Fides' AMR boxes as a Tack AMRDataSet: a box an image at its level's spacing,
    its fields views of its block's arrays (a copy for blocked components)."""
    d = _Data()
    body = _amr_body(d)
    try:
        amr = _read(body, d)
    except RuntimeError as error:
        if "Unknown key" not in str(error) and "not one of" not in str(error):
            raise
        pytest.skip("needs Fides with AMR")
    assert isinstance(amr, td.AMRDataSet)
    boxes = list(amr)
    assert sorted(level for level, _ in boxes) == [0, 0, 1]
    fine = next(box for level, box in boxes if level == 1)
    np.testing.assert_allclose(fine.positions()[1], [1.5, 2.0, 3.0])     # spacing 0.5
    np.testing.assert_array_equal(_host(fine.fields["density"].values), np.arange(32.0, 96.0))
    second = [box for level, box in boxes if level == 0][1]
    assert second.fields["density"].values._buffer.address == d.arrays["density"][1].ctypes.data
    np.testing.assert_allclose(second.positions()[0], [1.0, 2.0, 5.0])
    velocity = _host(fine.fields["velocity"].values)
    np.testing.assert_array_equal(velocity[0], [96.0, 96 + 64.0, 96 + 128.0])  # after box 0


def test_amr_ghost_layers_are_left_out():
    """A 2D hierarchy with a ghost layer: each box's interior (AMRDataSet takes no
    ghost cells)."""
    d = _Data()
    d.variable("domain_dims", np.array([5, 5, 1]))
    d.variable("box_lo", np.array([[0, 0, 0]]))
    d.variable("box_hi", np.array([[3, 3, -1]]))
    rho = np.arange(36.0).reshape(6, 6)              # (4 + 2) x (4 + 2), y slowest
    d.variable("rho", rho.reshape(-1))
    body = {"geometry": {"space": H1, "values": {"kind": "uniform", "dims": "domain_dims"}},
            "cells": [{"shape": "quad", "boxes": {"lo": "box_lo", "hi": "box_hi"},
                       "ghost_layers": 1}],
            "hierarchy": {"kind": "amr"},
            "fields": [{"name": "rho", "space": L2_0, "values": "rho"}]}
    try:
        amr = _read(body, d)
    except RuntimeError as error:
        if "Unknown key" not in str(error) and "not one of" not in str(error):
            raise
        pytest.skip("needs Fides with AMR")
    (level, box), = list(amr)
    assert box.num_cells == 16
    np.testing.assert_array_equal(_host(box.fields["rho"].values), rho[1:5, 1:5].reshape(-1))


def test_octree_forest():
    """Fides' octree forests as a Tack OctreeDataSet: two root cells, tree 0 refined
    once, tree 1 a hidden leaf; density one value a node."""
    d = _Data()
    d.variable("root_dims", np.array([3, 2, 2]))
    d.variable("tree", np.array([0] * 9 + [1], np.int64))
    d.variable("level", np.array([0] + [1] * 8 + [0], np.uint8))
    d.variable("key", np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 0], np.uint64))
    d.variable("mask", np.array([0] * 9 + [1], np.uint8))
    d.variable("density", np.arange(10.0))
    body = {
        "geometry": {"space": H1, "values": {"kind": "uniform", "dims": "root_dims"}},
        "cells": [{"shape": "hexahedron", "structured": {"dims": "root_dims"},
                   "refined": {"kind": "octree", "tree": "tree", "level": "level",
                               "key": "key"},
                   "hidden": "mask"}],
        "fields": [{"name": "density", "space": L2_0, "units": "g/cm^3",
                    "values": "density"}],
    }
    try:
        forest = _read(body, d)
    except RuntimeError as error:
        if "Unknown key" not in str(error) and "not one of" not in str(error):
            raise
        pytest.skip("needs Fides with octrees")
    assert isinstance(forest, td.OctreeDataSet)
    assert forest.num_nodes == 10
    np.testing.assert_array_equal(_host(forest.fields["density"]), np.arange(10.0))


def test_polydata_entries_and_field_data():
    """vtkPolyData's kinds as entries of cells of any size: a poly vertex of two points
    (two vertices), a line, a triangle strip (two triangles) and a quad; a cell
    field follows the cells the topology makes of them. Field data is left out, with
    a warning."""
    d = _Data()
    d.variable("points", np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0],
                                   [2, 1, 0]], float))
    d.variable("vo", np.array([0, 2], np.int64))
    d.variable("vc", np.array([4, 5], np.int64))
    d.variable("lo", np.array([0, 2], np.int64))
    d.variable("lc", np.array([0, 4], np.int64))
    d.variable("po", np.array([0, 4], np.int64))
    d.variable("pc", np.array([0, 1, 2, 3], np.int64))
    d.variable("so", np.array([0, 4], np.int64))
    d.variable("sc", np.array([1, 4, 2, 5], np.int64))
    d.variable("id", np.array([10.0, 20.0, 30.0, 40.0]))
    d.variable("history", np.array([1.0, 2.0]))
    body = {
        "geometry": {"space": H1, "values": "points"},
        "cells": [{"shape": "poly_vertex", "offsets": "vo", "connectivity": "vc"},
                  {"shape": "polyline", "offsets": "lo", "connectivity": "lc"},
                  {"shape": "polygon", "offsets": "po", "connectivity": "pc"},
                  {"shape": "triangle_strip", "offsets": "so", "connectivity": "sc"}],
        "fields": [{"name": "id", "space": L2_0, "values": "id"},
                   {"name": "history", "space": {"family": "whole_dataset"},
                    "values": "history"}],
    }
    try:
        with pytest.warns(UserWarning, match="history"):
            data = _read(body, d)[0]
    except RuntimeError as error:
        if "poly_vertex" not in str(error) and "Unknown" not in str(error):
            raise
        pytest.skip("needs Fides with polydata entries")
    # 2 vertices, 1 line, 1 quad, 2 triangles.
    assert data.num_cells == 6
    np.testing.assert_array_equal(_host(data.fields["id"].values),
                                  [10.0, 10.0, 20.0, 30.0, 40.0, 40.0])
    assert "history" not in data.fields


def _cube():
    """A 2 x 2 x 2 cube of hexahedra cut into blocks: four hexahedra, two hexahedra's
    tetrahedra, two hexahedra's wedges; its points, each block's rows, and the same
    mesh mixed (the twin)."""
    grid = td.uniform_grid((3, 3, 3), spacing=(0.5, 0.5, 0.5), dtype=tack.f64)
    hexes = td.extract_cells(grid, np.arange(grid.num_cells))
    rows = hexes.topology.connectivity.numpy().reshape(-1, 8)
    points = hexes.positions()
    every = td.tetrahedralize(hexes).topology.connectivity.numpy().reshape(-1, 4)
    centres = points[every].mean(axis=1)
    low, high = points[rows[4]].min(axis=0), points[rows[5]].max(axis=0)
    tets = every[np.all((centres > low) & (centres < high), axis=1)]
    wedges = np.concatenate([[h[[0, 1, 3, 4, 5, 7]], h[[1, 2, 3, 5, 6, 7]]] for h in rows[6:]])
    blocks = [("hexes", "hexahedron", rows[:4]), ("tets", "tetrahedron", tets),
              ("wedges", "wedge", wedges)]
    ids = {"hexahedron": 12, "tetrahedron": 10, "wedge": 13}
    types = np.concatenate([np.full(len(r), ids[s], np.uint8) for _, s, r in blocks])
    sizes = np.concatenate([np.full(len(r), r.shape[1]) for *_, r in blocks])
    twin = td.DataSet(td.UnstructuredTopology(
        types, np.r_[0, np.cumsum(sizes)], np.concatenate([r.ravel() for *_, r in blocks]),
        num_points=len(points)), points, dtype=tack.f64)
    return points, blocks, twin


def _cube_data():
    points, blocks, twin = _cube()
    d = _Data()
    d.variable("points", points)
    for name, _, rows in blocks:
        d.variable(f"{name}/connectivity", rows)
    cells = [{"name": n, "shape": s, "connectivity": f"{n}/connectivity"} for n, s, _ in blocks]
    return d, blocks, twin, cells


def test_cell_blocks_match_the_twin():
    """Blocks of one shape each: the rows are the producer's memory, and a point
    field and a cell field given per block integrate as the twin's."""
    d, blocks, twin, cells = _cube_data()
    x = np.asarray(twin.positions())
    d.variable("t", x[:, 0] + 2 * x[:, 1] - x[:, 2])
    for name, _, rows in blocks:
        d.variable(f"{name}/q", np.full(len(rows), 2.0))
    body = {
        "geometry": {"space": H1, "values": "points"},
        "cells": cells,
        "fields": [{"name": "t", "space": H1, "values": "t"},
                   {"name": "q", "space": L2_0, "values": "{block}/q"}],
    }
    data = _read(body, d)[0]
    assert data.num_cells == twin.num_cells
    twin.fields["t"] = td.Field(td.H1(twin), tack.array(d.arrays["t"][0]))
    ours = td.integrate(data, ["t", "q"]).values
    theirs = td.integrate(twin, ["t"]).values
    np.testing.assert_allclose(ours["t"], theirs["t"], rtol=1e-12)
    np.testing.assert_allclose(ours["q"], 2.0, rtol=1e-12)   # 2 over the unit cube


def test_l2_of_an_order_per_cell():
    d, blocks, twin, cells = _cube_data()
    counts = {"hexahedron": lambda p: (p + 1) ** 3,
              "tetrahedron": lambda p: (p + 1) * (p + 2) * (p + 3) // 6,
              "wedge": lambda p: (p + 1) ** 2 * (p + 2) // 2}
    for name, shape, rows in blocks:
        orders = (np.arange(len(rows)) % 3).astype(np.int32)
        d.variable(f"{name}/orders", orders)
        d.variable(f"{name}/u", np.ones(sum(counts[shape](int(p)) for p in orders)))
    body = {
        "geometry": {"space": H1, "values": "points"},
        "cells": cells,
        "fields": [{"name": "u", "space": {"family": "L2", "order": "per_cell"},
                    "values": "{block}/u", "orders": "{block}/orders"}],
    }
    data = _read(body, d)[0]
    space = data.fields["u"].space
    assert isinstance(space, td.L2) and space.varies
    np.testing.assert_allclose(td.integrate(data, ["u"]).values["u"], 1.0, rtol=1e-12)


@tack.func
def _position(x):
    return x


def test_curved_geometry():
    """A quadratic geometry in two blocks of hexahedra: its first values the points,
    a dof table per block (as Tack numbers an H1 space by entity). The cube's
    volume and a probe match the straight cube's."""
    from tack.dataset.carry import _node_entries

    grid = td.uniform_grid((3, 3, 3), spacing=(0.5, 0.5, 0.5), dtype=tack.f64)
    hexes = td.extract_cells(grid, np.arange(grid.num_cells))
    rows = hexes.topology.connectivity.numpy().reshape(-1, 8)
    entity = td.H1(hexes, order=2, basis="equispaced")
    nodes = td.interpolate(hexes, _position, entity, dtype=tack.vec(3, tack.f64)).values.numpy()
    index, _, _, total = _node_entries(entity, tack.array(np.zeros(entity.size)))
    table = index.numpy()[:total].reshape(-1, 27)
    d = _Data()
    d.variable("nodes", nodes)
    d.variable("n_points", np.array([hexes.num_points]))
    d.variable("a/connectivity", rows[:3])
    d.variable("b/connectivity", rows[3:])
    d.variable("a/dofs", table[:3])
    d.variable("b/dofs", table[3:])
    body = {
        "geometry": {"space": {"family": "H1", "order": 2, "basis": "equispaced"},
                     "values": "nodes", "num_points": "n_points", "dof_table": "{block}/dofs"},
        "cells": [{"name": n, "shape": "hexahedron", "connectivity": f"{n}/connectivity"}
                  for n in ("a", "b")],
        "fields": [],
    }
    data = _read(body, d)[0]
    assert data.geometry.space.order == 2 and data.num_points == hexes.num_points
    np.testing.assert_allclose(td.integrate(data).measure, 1.0, rtol=1e-12)


#: Each shape's corners on Tack's reference cell (a pyramid's in collapsed
#: coordinates, its apex any point at t = 1).
_REFERENCE = {
    "hexahedron": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                   [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    "tetrahedron": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "wedge": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
    "pyramid": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]],
}
_CLASSES = {"hexahedron": shapes.Hexahedron, "tetrahedron": shapes.Tetra,
            "wedge": shapes.Wedge, "pyramid": shapes.Pyramid}


def _straight(shape, corners, ref):
    """Points at reference coordinates ``ref`` of a straight cell with ``corners``."""
    x, y, t = np.atleast_2d(ref).T
    weights = {
        "hexahedron": [(1 - x) * (1 - y) * (1 - t), x * (1 - y) * (1 - t), x * y * (1 - t),
                       (1 - x) * y * (1 - t), (1 - x) * (1 - y) * t, x * (1 - y) * t, x * y * t,
                       (1 - x) * y * t],
        "tetrahedron": [1 - x - y - t, x, y, t],
        "wedge": [(1 - x - y) * (1 - t), x * (1 - t), y * (1 - t), (1 - x - y) * t, x * t,
                  y * t],
        "pyramid": [(1 - x) * (1 - y) * (1 - t), x * (1 - y) * (1 - t), x * y * (1 - t),
                    (1 - x) * y * (1 - t), t],
    }[shape]
    return np.stack(weights, axis=1) @ corners


def _bend(p):
    return np.stack([p[:, 0] + 0.1 * np.sin(2 * p[:, 1]), p[:, 1] + 0.05 * p[:, 0] * p[:, 2],
                     p[:, 2] + 0.1 * p[:, 0] * p[:, 1]], axis=1)


@tack.func
def _bend_tack(p):
    return tack.vec3(p[0] + 0.1 * tack.sin(2.0 * p[1]), p[1] + 0.05 * p[0] * p[2],
                     p[2] + 0.1 * p[0] * p[1])


def test_a_quadratic_geometry_of_every_shape():
    """One cell of each solid shape, its quadratic nodes in Tack's order of the shape
    (a dof table per block, of 27, 10, 18 and 18 nodes) and bent: Tack, which keeps
    one table width, numbers them by entity, and gets the bend's interpolant."""
    shift = np.array([2.0, 0.0, 0.0])
    corners = {"hexahedron": np.array(_REFERENCE["hexahedron"], float),
               "tetrahedron": np.array(_REFERENCE["tetrahedron"], float) + shift,
               "wedge": np.array(_REFERENCE["wedge"], float) + 2 * shift,
               "pyramid": np.array([[6, 0, 0], [7, 0, 0], [7, 1, 0], [6, 1, 0],
                                    [6.5, 0.5, 1]], float)}
    points = [p for c in corners.values() for p in c.tolist()]
    n_points = len(points)
    nodes, d, cells = list(points), _Data(), []
    first = 0
    for shape, c in corners.items():
        row = []
        for ref in np.asarray(bases.l2_nodes(_CLASSES[shape], 2)):
            reference = np.array(_REFERENCE[shape], float)
            hit = [i for i, r in enumerate(reference) if np.allclose(r, ref) or
                   (shape == "pyramid" and i == 4 and abs(ref[2] - 1) < 1e-12)]
            if hit:
                row.append(first + hit[0])
            else:
                row.append(len(nodes))
                nodes.append(_straight(shape, c, ref)[0].tolist())
        d.variable(f"{shape}/connectivity", np.arange(first, first + len(c))[None, :])
        d.variable(f"{shape}/dofs", np.array([row], np.int64))
        cells.append({"name": shape, "shape": shape, "connectivity": f"{shape}/connectivity"})
        first += len(c)
    d.variable("nodes", _bend(np.array(nodes)))
    d.variable("n_points", np.array([n_points]))
    body = {
        "geometry": {"space": {"family": "H1", "order": 2}, "values": "nodes",
                     "num_points": "n_points", "dof_table": "{block}/dofs"},
        "cells": cells,
        "fields": [],
    }
    data = _read(body, d)[0]
    straight = td.DataSet(data.topology, np.array(points), dtype=tack.f64)
    want = td.interpolate(straight, _bend_tack, data.geometry.space,
                          dtype=tack.vec(3, tack.f64)).values.numpy()
    np.testing.assert_allclose(_host(data.geometry.values), want, rtol=0, atol=1e-14)


def test_l2_at_the_producers_nodes():
    """An L2 field at the producer's own nodes (basis "nodal"): Gauss-Legendre
    hexahedra in Tack's order, and tetrahedra and wedges at shuffled lattices. Read
    through from_nodal, to_nodal gives the producer's values back."""
    from tack.dataset.nodal import to_nodal

    d, blocks, twin, cells = _cube_data()
    rng = np.random.default_rng(3)
    order = 2
    nodes = {"hexahedron": np.asarray(bases.l2_nodes(shapes.Hexahedron, order,
                                                     "gauss_legendre"))}
    for name, cls in (("tetrahedron", shapes.Tetra), ("wedge", shapes.Wedge)):
        lattice = np.asarray(bases.l2_nodes(cls, order))
        nodes[name] = lattice[rng.permutation(len(lattice))]
    for shape, at in nodes.items():
        d.variable(f"nodes/{shape}", at)
    values = {}
    for name, shape, rows in blocks:
        values[name] = rng.normal(size=len(rows) * len(nodes[shape]))
        d.variable(f"{name}/u", values[name])
    body = {
        "geometry": {"space": H1, "values": "points"},
        "cells": cells,
        "fields": [{"name": "u",
                    "space": {"family": "L2", "order": order, "basis": "nodal",
                              "nodes": {s: {str(order): f"nodes/{s}"} for s in nodes}},
                    "values": "{block}/u"}],
    }
    data = _read(body, d)[0]
    field = data.fields["u"]
    assert isinstance(field.space, td.L2)
    back = to_nodal(field, {s: {order: at} for s, at in nodes.items()})
    np.testing.assert_allclose(back, np.concatenate([values[n] for n, *_ in blocks]),
                               rtol=0, atol=1e-10)


#: CGNS's faces of each shape by their corners, F1 first, 0-based (CGNS's SIDS,
#: "Unstructured Grid Element Numbering Conventions"); a 2D cell's faces are its edges.
_CGNS_FACES = {
    "tetrahedron": [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
    "pyramid": [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    "wedge": [(0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5), (0, 2, 1), (3, 4, 5)],
    "hexahedron": [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (0, 4, 7, 3),
                   (4, 5, 6, 7)],
    "triangle": [(0, 1), (1, 2), (2, 0)],
    "quad": [(0, 1), (1, 2), (2, 3), (3, 0)],
}

_ONE_CELL = {  # VTK type, corners
    "tetrahedron": (10, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    "pyramid": (14, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]]),
    "wedge": (13, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]]),
    "hexahedron": (12, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1],
                        [1, 1, 1], [0, 1, 1]]),
    "triangle": (5, [[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
    "quad": (9, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]),
}


def _face_corners(data, face_set):
    """Each face of a face set as the frozenset of its point ids."""
    rows = data.topology.faces().rows.numpy().reshape(data.topology.faces().num_faces, -1)
    return {frozenset(int(p) for p in rows[f] if p >= 0) for f in face_set.numpy()}


@pytest.mark.parametrize("name", sorted(_CGNS_FACES))
def test_cgns_sides_are_the_faces_of_the_same_corners(name):
    from tack.interop.fides._tack_layout import _CGNS_SIDES, _SHAPES

    vtk_type, corners = _ONE_CELL[name]
    n = len(corners)
    cell = td.DataSet(td.UnstructuredTopology(np.array([vtk_type], np.uint8), np.array([0, n]),
                                              np.arange(n), num_points=n),
                      np.array(corners, np.float64), dtype=tack.f64)
    table = _CGNS_SIDES[_SHAPES[name]]
    assert len(table) == len(_CGNS_FACES[name]) == cell.topology.faces().num_faces
    for k, face in enumerate(_CGNS_FACES[name]):
        tagged = td.Set.from_sides(cell, [0], [table[k]])
        assert _face_corners(cell, tagged) == {frozenset(face)}, (name, k)


def test_sets():
    """A solver's boundary records -- a cell in its block and its CGNS face number --
    as a face set by template (blocks without the variable have none), a cell set by
    a list, and a point set: Tack's data.sets, the faces those of the same corners."""
    d, blocks, twin, cells = _cube_data()
    hexes = blocks[0][2]
    d.variable("hexes/wall_cells", np.array([0, 3], np.int64))
    d.variable("hexes/wall_sides", np.array([0, 5], np.uint8))        # CGNS F1 and F6
    d.variable("tets/solid", np.arange(len(blocks[1][2]), dtype=np.int64))
    d.variable("probe", np.array([0, 5], np.int64))
    body = {
        "geometry": {"space": H1, "values": "points"},
        "cells": cells,
        "fields": [],
        "sets": [
            {"name": "wall", "on": "faces", "side_order": "cgns",
             "cells": "{block}/wall_cells", "sides": "{block}/wall_sides"},
            {"name": "solid", "on": "cells", "cells": ["", "tets/solid", ""]},
            {"name": "probe", "on": "points", "ids": "probe"},
        ],
    }
    data = _read(body, d)[0]
    assert sorted(data.sets) == ["probe", "solid", "wall"]
    want = {frozenset(int(hexes[c][k]) for k in _CGNS_FACES["hexahedron"][f])
            for c, f in ((0, 0), (3, 5))}
    assert _face_corners(data, data.sets["wall"]) == want
    first_tet = len(hexes)
    np.testing.assert_array_equal(data.sets["solid"].numpy(),
                                  first_tet + np.arange(len(blocks[1][2])))
    np.testing.assert_array_equal(data.sets["probe"].numpy(), [0, 5])
