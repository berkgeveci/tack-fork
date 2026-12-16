# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for tack.interop.fides on Fides' finite-element IR: cells in blocks of one
shape, fields in spaces, sets, ghosts and global ids, and array descriptors.

A cube of hexahedra, tetrahedra and wedges is built twice: as Tack builds a mixed
mesh (the twin), and as blocks, either straight into the IR's layout as a Conduit
node or as a producer's Conduit node in Fides' finite_element data model, read by
``tack.interop.fides.Reader``. Fields read from the blocks must integrate, probe
and contour as the twin's do, and the blocks' rows and values must be the IR's
(the producer's) memory.
"""

import json

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import shapes
from tack.runtime.dispatch import env_flag

try:
    import conduit
    import fides  # noqa: F401

    from tack.interop import fides as tf
except ImportError:
    if env_flag("TACK_REQUIRE_FIDES"):
        raise
    tf = None

pytestmark = pytest.mark.skipif(tf is None, reason="needs Fides' Python bindings")

_SHAPE_IDS = {"hexahedron": 12, "tetrahedron": 10, "wedge": 13}


@tack.func
def _cubic(x):
    return 1.0 + x[0] * x[0] * x[1] - 0.5 * x[2] * x[2] * x[2] + x[0] * x[1] * x[2]


def _blocks():
    """A 2 x 2 x 2 cube of hexahedra: four kept, two cut into tetrahedra, two into
    wedges; the points and each block's rows, and the same mesh mixed."""
    grid = td.uniform_grid((3, 3, 3), spacing=(0.5, 0.5, 0.5), dtype=tack.f64)
    hexes = td.extract_cells(grid, np.arange(grid.num_cells))
    rows = hexes.topology.connectivity.numpy().reshape(-1, 8)
    points = hexes.positions()
    # Hexahedra 4 and 5 as tetrahedra on the same points (extract_cells would renumber them).
    every = td.tetrahedralize(hexes).topology.connectivity.numpy().reshape(-1, 4)
    centres = points[every].mean(axis=1)
    low, high = points[rows[4]].min(axis=0), points[rows[5]].max(axis=0)
    tets = every[np.all((centres > low) & (centres < high), axis=1)]
    wedges = np.concatenate([[h[[0, 1, 3, 4, 5, 7]], h[[1, 2, 3, 5, 6, 7]]] for h in rows[6:]])
    blocks = [("hexahedron", rows[:4]), ("tetrahedron", tets), ("wedge", wedges)]
    types = np.concatenate([np.full(len(r), _SHAPE_IDS[s], np.uint8) for s, r in blocks])
    sizes = np.concatenate([np.full(len(r), r.shape[1]) for _, r in blocks])
    mixed = td.DataSet(td.UnstructuredTopology(
        types, np.r_[0, np.cumsum(sizes)], np.concatenate([r.ravel() for _, r in blocks]),
        num_points=len(points)), points, dtype=tack.f64)
    return points, blocks, mixed


def _firsts(blocks):
    return np.cumsum([0] + [len(r) for _, r in blocks])


class _IR:
    """A Conduit node in the IR's layout and the arrays its leaves point into, which
    it keeps alive (Fides' IR keeps its buffers' owners)."""

    def __init__(self):
        self.node = conduit.Node()
        self.keep = []

    def external(self, leaf, values):
        values = np.ascontiguousarray(values)
        self.keep.append(values)
        leaf.set_external(values.reshape(-1))


def _ir(points, blocks, fields):
    """The IR of one item and one partition. ``fields`` is a list of ``(name, space,
    units, point values or None, per-block dict of arrays)``."""
    ir = _IR()
    p = ir.node["items"].append()["partitions"].append()
    p["coordinate_system/type"] = "array"
    ir.external(p["coordinate_system/values"], points)
    p["coordinate_system/values_num_components"] = np.int32(3)
    p["cell_set/type"] = "cell_blocks"
    for shape, rows in blocks:
        b = p["cell_set/cell_blocks"].append()
        b["shape"] = shape
        ir.external(b["connectivity"], rows)
        b["connectivity_num_components"] = np.int32(rows.shape[1])
    for name, space, units, values, per_block in fields:
        f = p["fields"].append()
        f["name"] = name
        for key, value in space.items():
            f[f"space/{key}"] = value if isinstance(value, str) else np.int32(value)
        if units:
            f["units"] = units
        if values is not None:
            ir.external(f["values"], values)
            if values.ndim == 2:
                f["values_num_components"] = np.int32(values.shape[1])
        for b in range(len(blocks) if per_block else 0):
            block = f["cell_blocks"].append()
            for key, arrays in per_block.items():
                ir.external(block[key], arrays[b])
    return ir


def _split(values, space, blocks):
    """A field's values on the mixed twin, cell values block by block."""
    offsets = space.offsets.numpy() if hasattr(space, "offsets") else np.arange(len(values) + 1)
    out, first = [], 0
    for _, rows in blocks:
        out.append(np.ascontiguousarray(values[offsets[first]:offsets[first + len(rows)]]))
        first += len(rows)
    return out


def test_the_cubes_blocks_fill_it():
    points, blocks, mixed = _blocks()
    np.testing.assert_allclose(td.integrate(mixed).measure, 1.0, rtol=1e-14)
    assert len(blocks[1][1]) == 12                    # two hexahedra's tetrahedra


def test_blocks_and_fields_come_as_they_are():
    """The points, every block's rows and every block's values are the IR's memory;
    the cells are the blocks' in order, each block a shape group; an L2 field of an
    order per cell, a cell field and a point field read as the twin built mixed."""
    points, blocks, mixed = _blocks()
    rng = np.random.default_rng(0)
    orders = np.concatenate([rng.integers(2, 5, len(blocks[0][1])),
                             np.full(len(blocks[1][1]), 3), np.full(len(blocks[2][1]), 2)])
    twin = td.L2(mixed, order=orders, basis="equispaced")
    w = td.interpolate(mixed, _cubic, twin, dtype=tack.f64).values.numpy()
    c = np.arange(mixed.num_cells, dtype=np.float64)
    v = np.ascontiguousarray(points * 2.0)
    first = _firsts(blocks)
    order_blocks = [orders[first[b]:first[b + 1]].astype(np.uint8) for b in range(len(blocks))]
    ir = _ir(points, blocks, [
        ("w", {"family": "L2", "order": "per_cell", "basis": "equispaced"}, "K", None,
         {"values": _split(w, twin, blocks), "orders": order_blocks}),
        ("c", {"family": "constant"}, None, None,
         {"values": [c[first[b]:first[b + 1]] for b in range(len(blocks))]}),
        ("v", {"family": "points"}, "m/s", v, None)])
    data = tf.to_dataset(ir.node)[0]
    groups = data.topology.groups()
    assert [(g.shape, g.start, g.count) for g in groups] == [
        (shapes.Hexahedron, 0, 4), (shapes.Tetra, 4, len(blocks[1][1])),
        (shapes.Wedge, first[2], 4)]
    held = ir.node["items"][0]["partitions"][0]
    for b, g in enumerate(groups):
        rows = held["cell_set/cell_blocks"][b]["connectivity"]
        assert g.args[0]._buffer.address == rows.ctypes.data          # the rows, as given
    assert data.geometry.values._buffer.address == held["coordinate_system/values"].ctypes.data
    parts = data.fields["w"].values._cell_block_parts[0]
    assert parts[1]._buffer.address == held["fields"][0]["cell_blocks"][1]["values"].ctypes.data
    assert data.fields["w"].unit == "K" and data.fields["v"].unit == "m/s"
    mixed.fields["w"] = td.Field(twin, tack.array(w))
    np.testing.assert_allclose(td.integrate(data, fields=["w"]).values["w"],
                               td.integrate(mixed, fields=["w"]).values["w"], rtol=1e-14)
    np.testing.assert_array_equal(td.values_at_centers(data, "c").values.numpy(), c)
    pts = np.random.default_rng(5).random((200, 3)) * 0.98 + 0.01
    np.testing.assert_allclose(td.probe(data, pts).fields["w"].values.numpy(),
                               td.probe(mixed, pts).fields["w"].values.numpy(), rtol=0,
                               atol=1e-13)
    assert td.contour(data, "w", [1.1]).num_cells == td.contour(mixed, "w", [1.1]).num_cells
    assert td.extract_surface(data).num_cells == td.extract_surface(mixed).num_cells


def test_an_h1_field_by_its_dof_tables():
    """An H1 field above order 1 comes as its values (the points' first) and each
    block's dof table: read as H1(dofs=table), it is the field (numbered by entity
    on the twin)."""
    from tack.dataset.carry import _node_entries

    grid = td.uniform_grid((3, 3, 3), spacing=(0.5, 0.5, 0.5), dtype=tack.f64)
    hexes = td.extract_cells(grid, np.arange(grid.num_cells))
    rows = hexes.topology.connectivity.numpy().reshape(-1, 8)
    blocks = [("hexahedron", rows[:3]), ("hexahedron", rows[3:])]
    entity = td.H1(hexes, order=2, basis="equispaced")
    u = td.interpolate(hexes, _cubic, entity, dtype=tack.f64).values.numpy()
    index, entry, _, total = _node_entries(entity, tack.array(u))
    table = index.numpy()[:total].reshape(-1, 27)
    ir = _ir(hexes.positions(), blocks, [
        ("u", {"family": "H1", "order": 2, "basis": "equispaced"}, None, u,
         {"dof_table": [np.ascontiguousarray(table[:3]), np.ascontiguousarray(table[3:])]})])
    data = tf.to_dataset(ir.node)[0]
    field = data.fields["u"]
    assert field.space.dofs is not None and field.space.order == 2
    pts = np.random.default_rng(1).random((100, 3)) * 0.98 + 0.01
    hexes.fields["u"] = td.Field(entity, tack.array(u))
    np.testing.assert_allclose(td.probe(data, pts).fields["u"].values.numpy(),
                               td.probe(hexes, pts).fields["u"].values.numpy(), rtol=0,
                               atol=1e-13)


def test_a_nodal_basis_is_refused():
    points, blocks, _ = _blocks()
    ir = _ir(points, blocks, [("n", {"family": "L2", "order": 2, "basis": "nodal"}, None,
                               None, {"values": [np.zeros(len(r) * 27) for _, r in blocks]})])
    with pytest.raises(NotImplementedError, match="nodal"):
        tf.to_dataset(ir.node)


# -- through Fides' reader ---------------------------------------------------------------


class _Producer:
    """A producer's Conduit node in Fides' finite_element layout (variables and the
    metadata naming them), keeping every array it hands Conduit alive."""

    SCHEMA = json.dumps({"finite_element": {
        "data_sources": [{"name": "source", "type": "conduit"}]}})

    def __init__(self, points, blocks):
        if not _has_prototype():
            pytest.skip("needs Fides with the finite_element prototype (the tack layout "
                        "replaces it)")
        self.node, self.keep = conduit.Node(), {}
        self.variable("points", points)
        self.meta("coordinates", "points")
        names = self.node["finite_element/cell_blocks/names"]
        for b, (shape, rows) in enumerate(blocks):
            names.append().set(f"b{b}")
            self.meta(f"cell_blocks/b{b}/shape", shape)
            self.meta(f"cell_blocks/b{b}/connectivity", self.variable(f"b{b}_rows", rows))

    def variable(self, name, values):
        values = np.ascontiguousarray(values)
        self.keep[name] = values
        self.node.fetch(f"variables/{name}/shape").set(np.array(values.shape, np.int64))
        self.node.fetch(f"variables/{name}/data").set_external(values.reshape(-1))
        return name

    def meta(self, path, value):
        put(self.node, "finite_element/" + path, value)

    def read(self):
        with tf.Reader(self.SCHEMA, {"source": self.node}) as reader:
            return reader.read()[0]


_PROTOTYPE = []


def _has_prototype():
    """Whether the installed Fides has the finite_element prototype's data model."""
    if not _PROTOTYPE:
        try:
            with tf.Reader(_Producer.SCHEMA, {"source": conduit.Node()}) as reader:
                reader.read()
        except RuntimeError as error:
            _PROTOTYPE.append("Schema body must contain" not in str(error))
        else:
            _PROTOTYPE.append(True)
    return _PROTOTYPE[0]


def put(node, path, value):
    """Writes ``value`` at ``path``: a dict as a descriptor (its keys below ``path``),
    a list of strings as a list, a list of dicts as slots ``0``, ``1``, ..."""
    if node.has_path(path):
        node.remove(path=path)
    if isinstance(value, dict):
        for key, v in value.items():
            put(node, f"{path}/{key}", v)
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        names = node.fetch(path)
        for v in value:
            names.append().set(v)
    elif isinstance(value, list) and all(isinstance(v, dict) for v in value):
        for i, v in enumerate(value):
            put(node, f"{path}/{i}", v)
    else:
        node[path] = value


def test_from_a_producer_through_fides():
    """End to end: a producer's Conduit node in Fides' finite_element layout, read by
    Reader: the blocks' rows and the fields' blocks are the producer's memory, and the
    fields are the twin's."""
    points, blocks, mixed = _blocks()
    rng = np.random.default_rng(3)
    first = _firsts(blocks)
    orders = np.concatenate([rng.integers(1, 5, len(blocks[0][1])),
                             np.full(len(blocks[1][1]), 3), np.full(len(blocks[2][1]), 2)])
    twin = td.L2(mixed, order=orders, basis="equispaced")
    w = td.interpolate(mixed, _cubic, twin, dtype=tack.f64).values.numpy()
    producer = _Producer(points, [(s, r.astype(np.int64)) for s, r in blocks])
    f = "fields/w/"
    producer.meta(f + "space/family", "L2")
    producer.meta(f + "space/order", "per_cell")
    producer.meta(f + "space/basis", "equispaced")
    producer.meta(f + "units", "K")
    for b, part in enumerate(_split(w, twin, blocks)):
        producer.meta(f + f"cell_blocks/b{b}/values", producer.variable(f"w_b{b}", part))
        producer.meta(f + f"cell_blocks/b{b}/orders", producer.variable(
            f"w_b{b}_orders", orders[first[b]:first[b + 1]].astype(np.uint8)))
    data = producer.read()
    for b, g in enumerate(data.topology.groups()):
        assert g.args[0]._buffer.address == producer.keep[f"b{b}_rows"].ctypes.data
    parts = data.fields["w"].values._cell_block_parts[0]
    assert parts[0]._buffer.address == producer.keep["w_b0"].ctypes.data
    assert data.fields["w"].unit == "K"
    mixed.fields["w"] = td.Field(twin, tack.array(w))
    np.testing.assert_allclose(td.integrate(data, fields=["w"]).values["w"],
                               td.integrate(mixed, fields=["w"]).values["w"], rtol=1e-14)
    assert td.contour(data, "w", [1.1]).num_cells == td.contour(mixed, "w", [1.1]).num_cells


def test_ghosts_and_global_ids():
    points, blocks, _ = _blocks()
    producer = _Producer(points, blocks)
    point_marks = np.zeros(len(points), np.uint8)
    point_marks[[0, 5]] = 1
    producer.meta("ghosts/points", producer.variable("pg", point_marks))
    producer.meta("global_ids/points", producer.variable(
        "pid", np.arange(len(points), dtype=np.int64) + 1000))
    # Ghost marks on the tetrahedra alone; global ids on every block.
    tet_marks = np.zeros(len(blocks[1][1]), np.uint8)
    tet_marks[:2] = 1
    producer.meta("cell_blocks/b1/ghosts", producer.variable("tg", tet_marks))
    for b, (_, rows) in enumerate(blocks):
        producer.meta(f"cell_blocks/b{b}/global_ids", producer.variable(
            f"cid{b}", np.arange(len(rows), dtype=np.int64) + 100 * b))
    data = producer.read()
    first = _firsts(blocks)
    expected = np.zeros(first[-1], np.uint8)
    expected[first[1]:first[1] + 2] = 1
    cells = data.ghosts.cells.numpy()
    np.testing.assert_array_equal(cells[expected == 1], 1)                 # VTK's duplicate bit
    assert data.ghosts.points.numpy()[0] == 1
    np.testing.assert_array_equal(data.global_ids.points.numpy(), np.arange(len(points)) + 1000)
    np.testing.assert_array_equal(
        data.global_ids.cells.numpy(),
        np.concatenate([np.arange(len(r)) + 100 * b for b, (_, r) in enumerate(blocks)]))


def test_sets():
    points, blocks, _ = _blocks()
    producer = _Producer(points, blocks)
    producer.meta("sets/names", ["wall", "solid", "corners"])
    producer.meta("sets/wall/on", "faces")
    producer.meta("sets/wall/cell_blocks/b0/cells", producer.variable(
        "wall_cells", np.array([0, 1], np.int32)))
    producer.meta("sets/wall/cell_blocks/b0/sides", producer.variable(
        "wall_sides", np.array([0, 4], np.int8)))
    producer.meta("sets/solid/on", "cells")
    producer.meta("sets/solid/cell_blocks/b2/cells", producer.variable(
        "solid_cells", np.array([1, 3], np.int64)))
    producer.meta("sets/corners/on", "points")
    producer.meta("sets/corners/ids", producer.variable("corners", np.array([0, 26], np.int64)))
    data = producer.read()
    assert list(data.sets) == ["wall", "solid", "corners"]
    first = _firsts(blocks)
    np.testing.assert_array_equal(data.sets["solid"].ids.numpy(), first[2] + np.array([1, 3]))
    np.testing.assert_array_equal(data.sets["corners"].ids.numpy(), [0, 26])
    assert data.sets["wall"].on == "faces" and data.sets["wall"].ids.numpy().size == 2


def test_cgns_side_order_is_refused():
    points, blocks, _ = _blocks()
    producer = _Producer(points, blocks)
    producer.meta("sets/names", ["wall"])
    producer.meta("sets/wall/on", "faces")
    producer.meta("sets/wall/side_order", "cgns")
    producer.meta("sets/wall/cell_blocks/b0/cells", producer.variable("c", np.array([0])))
    producer.meta("sets/wall/cell_blocks/b0/sides", producer.variable("s", np.array([1])))
    with pytest.raises(NotImplementedError, match="cgns"):
        producer.read()


# -- array descriptors -------------------------------------------------------------------


def test_views_of_one_connectivity_share_it():
    """Every block's rows a view of one connectivity of every cell: each block's group
    reads its stretch of that one array, nothing copied."""
    points, blocks, mixed = _blocks()
    producer = _Producer(points, blocks)
    flat = np.concatenate([r.reshape(-1) for _, r in blocks]).astype(np.int64)
    producer.variable("all_rows", flat)
    start = 0
    for b, (_, rows) in enumerate(blocks):
        producer.meta(f"cell_blocks/b{b}/connectivity",
                      {"kind": "view", "base": "all_rows", "start": start, "size": rows.size})
        start += rows.size
    data = producer.read()
    base = producer.keep["all_rows"].ctypes.data
    start = 0
    for (_, rows), g in zip(blocks, data.topology.groups(), strict=True):
        assert g.args[0]._buffer.address == base + 8 * start
        start += rows.size
    np.testing.assert_allclose(td.integrate(data).measure, td.integrate(mixed).measure)


def test_implicit_fields_stay_implicit():
    """Constant, counting, permutation and concatenated values are Tack's implicit
    arrays, computing what Fides' materialize computes."""
    points, blocks, mixed = _blocks()
    producer = _Producer(points, blocks)
    n = [len(r) for _, r in blocks]
    # material: a constant per block.
    producer.meta("fields/material/space/family", "cells")
    for b in range(3):
        producer.meta(f"fields/material/cell_blocks/b{b}/values",
                      {"kind": "constant", "value": float(b), "dtype": "float64"})
    # serial: counting over the points.
    producer.meta("fields/serial/space/family", "points")
    producer.meta("fields/serial/values", {"kind": "counting", "start": 10, "step": 2,
                                           "dtype": "int64"})
    # looked_up: a table read by an id per hexahedron; the tets and wedges one
    # array of both, concatenated.
    producer.variable("table", np.array([10.0, 20.0, 30.0]))
    producer.variable("hex_ids", np.array([2, 0, 1, 1], np.int32))
    producer.variable("tw", np.arange(n[1] + n[2], dtype=np.float64))
    producer.meta("fields/looked_up/space/family", "cells")
    producer.meta("fields/looked_up/cell_blocks/b0/values",
                  {"kind": "permutation", "base": "table", "ids": "hex_ids"})
    producer.meta("fields/looked_up/cell_blocks/b1/values",
                  {"kind": "view", "base": "tw", "start": 0, "size": n[1]})
    producer.meta("fields/looked_up/cell_blocks/b2/values",
                  {"kind": "view", "base": "tw", "start": n[1], "size": n[2]})
    data = producer.read()
    material = data.fields["material"].values
    assert [type(p).__name__ for p in material._cell_block_parts[0]] == ["ConstantArray"] * 3
    np.testing.assert_array_equal(tack.arrays.to_host(tack.arrays.materialize(material)),
                                  np.repeat([0.0, 1.0, 2.0], n))
    serial = data.fields["serial"].values
    assert type(serial).__name__ == "CountingArray"
    np.testing.assert_array_equal(tack.arrays.to_host(tack.arrays.materialize(serial)),
                                  10 + 2 * np.arange(len(points)))
    looked_up = tack.arrays.to_host(tack.arrays.materialize(data.fields["looked_up"].values))
    np.testing.assert_array_equal(looked_up, np.r_[[30.0, 10.0, 20.0, 20.0],
                                                   np.arange(n[1] + n[2])])
    assert type(data.fields["looked_up"].values._cell_block_parts[0][0]).__name__ == \
        "Permutation"
    # The filters read them as they read stored values.
    np.testing.assert_array_equal(td.values_at_centers(data, "material").values.numpy(),
                                  np.repeat([0.0, 1.0, 2.0], n))


def test_a_regrouped_descriptor_is_computed_by_fides():
    """A slot that regroups a descriptor (rows of corners from a counting array) has no
    implicit array of Tack's: Fides computes it."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                       [1, 1, 1], [2, 0, 0], [2, 1, 0], [2, 0, 1]], np.float64)
    producer = _Producer(points, [("tetrahedron", np.zeros((0, 4), np.int64))])
    producer.meta("cell_blocks/b0/connectivity", {"kind": "counting", "size": 8,
                                                  "dtype": "int64"})
    data = producer.read()
    assert data.num_cells == 2
    np.testing.assert_array_equal(data.topology.connectivity.numpy() if hasattr(
        data.topology.connectivity, "numpy") else tack.arrays.to_host(
        tack.arrays.materialize(data.topology.connectivity)), np.arange(8))
