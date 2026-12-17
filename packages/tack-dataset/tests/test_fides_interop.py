# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for tack.interop.fides: Fides' IR as Tack datasets.

Each IR is built in the test, as a Conduit node in the layout of Fides'
``docs/dev/ir.md``, or written to a BP file with Fides' writer and read back
with ``Reader``, so the tests need no data files. The points, cells and fields
Tack gets are checked against the arrays the IR was built from, and sharing
against the same arrays changed after the conversion.
"""

import gc
import warnings

import numpy as np
import pytest

import tack
from tack.runtime.dispatch import env_flag

try:
    import conduit
    import fides

    from tack.interop import fides as tf
except ImportError:
    if env_flag("TACK_REQUIRE_FIDES"):
        raise
    fides = None

pytestmark = pytest.mark.skipif(fides is None, reason="needs Fides' Python bindings")


def _partition(node, item=0):
    items = node["items"]
    while items.number_of_children() <= item:
        items.append()
    return items.child(item)["partitions"].append()


def _uniform(p, dims, origin, spacing, start=(0, 0, 0)):
    cs = p["coordinate_system"]
    cs["type"] = "uniform"
    cs["dims"].set(np.array(dims, np.int64))
    cs["origin"].set(np.array(origin, np.float64))
    cs["spacing"].set(np.array(spacing, np.float64))
    cells = p["cell_set"]
    cells["type"] = "structured"
    cells["dims"].set(np.array(dims, np.int64))
    cells["start"].set(np.array(start, np.int64))


def _field(p, name, association, values, external=False):
    """A field of ``values``, copied into the node; ``external`` puts the caller's own
    memory there instead (Conduit does not keep it alive: the caller must)."""
    f = p["fields"].append()
    f["name"] = name
    f["association"] = association
    values = np.asarray(values)
    flat = values.reshape(-1)
    f["values"].set_external(flat) if external else f["values"].set(flat.copy())
    if values.ndim == 2:
        f["values_num_components"] = np.int64(values.shape[1])
    return f


def _points(p, points, external=False):
    cs = p["coordinate_system"]
    cs["type"] = "array"
    flat = points.reshape(-1)
    cs["values"].set_external(flat) if external else cs["values"].set(flat.copy())
    cs["values_num_components"] = np.int64(3)


def _grid_points(dims, origin, spacing, start=(0, 0, 0)):
    """The points of a grid, x fastest."""
    i, j, k = np.meshgrid(*(np.arange(s, s + d) for s, d in zip(start, dims)), indexing="ij")
    ijk = np.stack([i.ravel("F"), j.ravel("F"), k.ravel("F")], 1)
    return np.asarray(origin) + ijk * np.asarray(spacing)


def _cells(data):
    """``(types, offsets, connectivity)`` of an unstructured topology, on the host."""
    t = data.topology
    return (tack.arrays.to_host(t.types).reshape(-1), tack.arrays.to_host(t.offsets).reshape(-1),
            tack.arrays.to_host(t.connectivity).reshape(-1))


# -- coordinate systems and cell sets ----------------------------------------------------


def test_uniform_blocks_take_their_place_from_start():
    node, keep = conduit.Node(), []
    for block in range(2):
        p = _partition(node)
        _uniform(p, (4, 3, 2), (1.0, 2.0, 3.0), (0.5, 1.0, 2.0), start=(0, 0, block))
        keep.append(np.arange(24, dtype=np.float64) + 100 * block)
        _field(p, "temperature", "points", keep[-1])
    data = tf.to_dataset(node)
    assert isinstance(data, tack.dataset.PartitionedDataSet) and len(data) == 2
    for block, piece in enumerate(data):
        assert type(piece.geometry.values).__name__ == "UniformCoordinates"
        assert type(piece.topology).__name__ == "StructuredTopology"
        expected = _grid_points((4, 3, 2), (1.0, 2.0, 3.0), (0.5, 1.0, 2.0), (0, 0, block))
        np.testing.assert_allclose(piece.positions(), expected)
        assert piece.num_cells == 3 * 2 * 1
        np.testing.assert_array_equal(piece.fields["temperature"].values.numpy(), keep[block])


def test_rectilinear_points_are_a_cartesian_product():
    node = conduit.Node()
    p = _partition(node)
    x, y, z = np.array([0.0, 1.0, 3.0]), np.array([0.0, 0.5]), np.array([-1.0, 0.0, 4.0, 5.0])
    cs = p["coordinate_system"]
    cs["type"] = "rectilinear"
    for name, axis in zip("xyz", (x, y, z)):
        cs[f"{name}_values"].set_external(axis)
    p["cell_set/type"] = "structured"
    p["cell_set/dims"].set(np.array([3, 2, 4], np.int64))
    piece = tf.to_dataset(node)[0]
    assert type(piece.geometry.values).__name__ == "CartesianProduct"
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    expected = np.stack([X.ravel("F"), Y.ravel("F"), Z.ravel("F")], 1)
    np.testing.assert_allclose(piece.positions(), expected)
    assert piece.num_cells == 2 * 1 * 3


def test_curvilinear_points_are_shared():
    node = conduit.Node()
    p = _partition(node)
    points = _grid_points((3, 3, 2), (0, 0, 0), (1, 1, 1)) * [1.0, 2.0, 0.5]
    points[:, 2] += 0.1 * points[:, 0] ** 2                 # curved
    _points(p, points, external=True)
    p["cell_set/type"] = "structured"
    p["cell_set/dims"].set(np.array([3, 3, 2], np.int64))
    piece = tf.to_dataset(node)[0]
    np.testing.assert_allclose(piece.positions(), points)
    points[0] = [9.0, 9.0, 9.0]                             # the IR's memory, not a copy
    assert np.allclose(piece.positions()[0], [9.0, 9.0, 9.0])


def test_composite_points_are_components():
    node = conduit.Node()
    p = _partition(node)
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float64)
    axes = [np.ascontiguousarray(points[:, c]) for c in range(3)]
    cs = p["coordinate_system"]
    cs["type"] = "composite"
    for name, axis in zip("xyz", axes):
        cs[f"{name}_values"].set_external(axis)
    p["cell_set/type"] = "single_type"
    p["cell_set/shape"] = "tetrahedron"
    p["cell_set/verts_per_cell"] = np.int32(4)
    p["cell_set/connectivity"].set(np.arange(4, dtype=np.int32))
    piece = tf.to_dataset(node)[0]
    assert "Components" in type(piece.geometry.values).__name__
    np.testing.assert_allclose(piece.positions(), points)


def test_single_type_cells_are_implicit():
    node = conduit.Node()
    p = _partition(node)
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]], np.float64)
    _points(p, points)
    connectivity = np.array([0, 1, 2, 1, 3, 2], np.int64)
    p["cell_set/type"] = "single_type"
    p["cell_set/shape"] = "triangle"
    p["cell_set/verts_per_cell"] = np.int32(3)
    p["cell_set/connectivity"].set_external(connectivity)
    _field(p, "area", "cells", np.array([0.5, 0.5], np.float32))
    piece = tf.to_dataset(node)[0]
    t = piece.topology
    assert type(t.types).__name__ == "ConstantArray"
    assert type(t.offsets).__name__ == "CountingArray"
    types, offsets, conn = _cells(piece)
    np.testing.assert_array_equal(types, [5, 5])
    np.testing.assert_array_equal(offsets, [0, 3, 6])
    np.testing.assert_array_equal(conn, connectivity)
    assert piece.fields["area"].values.numpy().dtype == np.float32   # its own type, shared


def test_explicit_mixed_cells():
    node = conduit.Node()
    p = _partition(node)
    # A hexahedron, a wedge on its top, a tetrahedron beside it, a quad polygon.
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                       [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
                       [0, 0, 2], [1, 0, 2], [2, 0, 0]], np.float64)
    _points(p, points)
    types = np.array([12, 13, 10, 7], np.uint8)
    counts = np.array([8, 6, 4, 4], np.int32)
    conn = np.array([0, 1, 2, 3, 4, 5, 6, 7,
                     4, 5, 6, 8, 9, 6,
                     1, 10, 2, 5,
                     0, 1, 5, 4], np.int32)
    c = p["cell_set"]
    c["type"] = "explicit"
    c["cell_types"].set_external(types)
    c["number_of_vertices"].set_external(counts)
    c["connectivity"].set_external(conn)
    _field(p, "id", "cells", np.arange(4, dtype=np.int32))
    piece = tf.to_dataset(node)[0]
    got_types, offsets, got_conn = _cells(piece)
    np.testing.assert_array_equal(got_types, [12, 13, 10, 9])      # the 4-gon is a quad
    np.testing.assert_array_equal(offsets, [0, 8, 14, 18, 22])
    np.testing.assert_array_equal(got_conn, conn)
    assert piece.topology.id_dtype == tack.i32                     # the connectivity's own


def test_explicit_constant_cell_types():
    node = conduit.Node()
    p = _partition(node)
    _points(p, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float64))
    c = p["cell_set"]
    c["type"] = "explicit"
    c["cell_types/constant"] = np.uint8(1)
    c["cell_types/value"] = np.uint8(10)
    c["number_of_vertices"].set(np.array([4, 4], np.int32))
    c["connectivity"].set(np.array([0, 1, 2, 3, 1, 2, 3, 4], np.int64))
    piece = tf.to_dataset(node)[0]
    assert type(piece.topology.types).__name__ == "ConstantArray"
    assert piece.num_cells == 2


def test_explicit_polylines():
    node = conduit.Node()
    p = _partition(node)
    _points(p, np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]], np.float64))
    c = p["cell_set"]
    c["type"] = "explicit"
    c["cell_types"].set(np.array([4, 3], np.uint8))
    c["number_of_vertices"].set(np.array([3, 2], np.int32))
    c["connectivity"].set(np.array([0, 1, 2, 2, 3], np.int64))
    piece = tf.to_dataset(node)[0]
    assert type(piece.topology).__name__ == "PolylineTopology"
    assert piece.num_cells == 2


def test_explicit_refuses_shapes_tack_lacks():
    node = conduit.Node()
    p = _partition(node)
    _points(p, np.zeros((10, 3)))
    c = p["cell_set"]
    c["type"] = "explicit"
    c["cell_types"].set(np.array([24], np.uint8))              # a quadratic tetrahedron
    c["number_of_vertices"].set(np.array([10], np.int32))
    c["connectivity"].set(np.arange(10, dtype=np.int64))
    with pytest.raises(NotImplementedError, match=r"\[24\]"):
        tf.to_dataset(node)


def _polydata(p, **kinds):
    c = p["cell_set"]
    c["type"] = "polydata"
    for kind, (offsets, conn) in kinds.items():
        c[f"{kind}/offsets"].set(np.asarray(offsets, np.int64))
        c[f"{kind}/connectivity"].set(np.asarray(conn, np.int64))


def test_polydata_of_polygons_keeps_its_arrays():
    node = conduit.Node()
    p = _partition(node)
    _points(p, np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0],
                         [3, 0.5, 0]], np.float64))
    _polydata(p, polys=([0, 4, 7, 12], [0, 1, 2, 3, 1, 4, 2, 4, 6, 5, 2, 4]))
    piece = tf.to_dataset(node)[0]
    types, offsets, conn = _cells(piece)
    np.testing.assert_array_equal(types, [9, 5, 7])
    np.testing.assert_array_equal(offsets, [0, 4, 7, 12])


def test_polydata_of_several_kinds_in_vtk_order():
    node = conduit.Node()
    p = _partition(node)
    _points(p, np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]],
                        np.float64))
    # A vertex, a line, a triangle, and a strip of two triangles: five cells.
    _polydata(p, verts=([0, 1], [3]), lines=([0, 2], [0, 4]), polys=([0, 3], [0, 1, 2]),
              strips=([0, 4], [1, 4, 2, 5]))
    _field(p, "kind", "cells", np.array([1.0, 2.0, 3.0, 4.0]))
    piece = tf.to_dataset(node)[0]
    types, offsets, conn = _cells(piece)
    np.testing.assert_array_equal(types, [1, 3, 5, 5, 5])
    np.testing.assert_array_equal(conn, [3, 0, 4, 0, 1, 2, 1, 4, 2, 2, 4, 5])  # wound alike
    # The strip's two triangles both take its value.
    np.testing.assert_array_equal(piece.fields["kind"].values.numpy(), [1, 2, 3, 4, 4])


def test_polydata_of_lines():
    node = conduit.Node()
    p = _partition(node)
    _points(p, np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], np.float64))
    _polydata(p, lines=([0, 3, 5], [0, 1, 2, 2, 3]))
    piece = tf.to_dataset(node)[0]
    assert type(piece.topology).__name__ == "PolylineTopology"
    assert piece.num_cells == 2


# -- fields ------------------------------------------------------------------------------


def _small_grid(node=None):
    node = node if node is not None else conduit.Node()
    p = _partition(node)
    _uniform(p, (3, 2, 2), (0, 0, 0), (1, 1, 1))
    return node, p


def test_fields_vectors_and_names_of_both_associations():
    node, p = _small_grid()
    velocity = np.arange(36, dtype=np.float64).reshape(12, 3)
    _field(p, "velocity", "points", velocity)
    _field(p, "pressure", "points", np.arange(12, dtype=np.float32))
    _field(p, "pressure", "cells", np.array([7.0, 8.0], np.float32))
    piece = tf.to_dataset(node)[0]
    np.testing.assert_array_equal(piece.fields["velocity"].values.numpy(), velocity)
    point = piece.fields["pressure", tack.dataset.H1]
    cell = piece.fields["pressure", tack.dataset.Constant]
    np.testing.assert_array_equal(point.values.numpy(), np.arange(12))
    np.testing.assert_array_equal(cell.values.numpy(), [7.0, 8.0])


def test_fields_share_the_ir_memory():
    node, p = _small_grid()
    values = np.arange(12, dtype=np.float64)
    _field(p, "t", "points", values, external=True)
    piece = tf.to_dataset(node)[0]
    values[3] = -1.0
    assert piece.fields["t"].values.numpy()[3] == -1.0


def test_dtype_converts_floating_point():
    node, p = _small_grid()
    _field(p, "t", "points", np.arange(12, dtype=np.float64))
    _field(p, "n", "points", np.arange(12, dtype=np.int32))
    piece = tf.to_dataset(node, dtype=tack.f32)[0]
    assert piece.fields["t"].values.numpy().dtype == np.float32
    assert piece.fields["n"].values.numpy().dtype == np.int32


def test_ghost_marks_are_not_a_field():
    node, p = _small_grid()
    marks = np.array([0, 1], np.uint8)
    _field(p, "vtkGhostType", "cells", marks)
    _field(p, "t", "cells", np.array([1.0, 2.0]))
    piece = tf.to_dataset(node)[0]
    assert "vtkGhostType" not in piece.fields
    np.testing.assert_array_equal(piece.ghosts.cells.numpy(), marks)


def test_whole_dataset_fields_are_left_out_with_a_warning():
    node, p = _small_grid()
    _field(p, "cycle", "whole_dataset", np.array([12], np.int64))
    _field(p, "t", "points", np.arange(12, dtype=np.float64))
    with pytest.warns(UserWarning, match=r"\['cycle'\].*#677"):
        piece = tf.to_dataset(node)[0]
    assert list(piece.fields) == ["t"]


# -- what is refused ---------------------------------------------------------------------


def test_custom_types_are_refused():
    node = conduit.Node()
    p = _partition(node)
    p["coordinate_system/type"] = "fides/xgc"
    p["cell_set/type"] = "fides/xgc"
    with pytest.raises(NotImplementedError, match="fides/xgc"):
        tf.to_dataset(node)


def test_cell_grids_are_refused():
    node = conduit.Node()
    p = _partition(node)
    p["cell_grid/cell_types"].append()["cell_type_name"] = "vtkDGHex"
    with pytest.raises(NotImplementedError, match="cell-grid"):
        tf.to_dataset(node)


def test_soa_fields_are_refused():
    node, p = _small_grid()
    f = p["fields"].append()
    f["name"] = "v"
    f["association"] = "points"
    f["components"].append()["values"].set(np.zeros(12))
    with pytest.raises(NotImplementedError, match="SOA"):
        tf.to_dataset(node)


# -- items -------------------------------------------------------------------------------


def test_named_items_are_a_dict():
    node = conduit.Node()
    for i, name in enumerate(["fluid", "solid"]):
        p = _partition(node, i)
        node["items"].child(i)["name"] = name
        _uniform(p, (2, 2, 2), (i, 0, 0), (1, 1, 1))
    data = tf.to_dataset(node)
    assert list(data) == ["fluid", "solid"]
    assert len(data["solid"]) == 1


def test_unnamed_items_are_numbered():
    node = conduit.Node()
    for i in range(2):
        _uniform(_partition(node, i), (2, 2, 2), (0, 0, 0), (1, 1, 1))
    assert list(tf.to_dataset(node)) == ["item0", "item1"]


def test_fides_ir_built_in_python():
    ir = fides.IR()
    item = ir.add_item()
    p = ir.add_partition(item)
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float64)
    p["coordinate_system/type"] = "array"
    ir.bind(p["coordinate_system"], "values", points)
    p["cell_set/type"] = "single_type"
    p["cell_set/shape"] = "triangle"
    p["cell_set/verts_per_cell"] = np.int32(3)
    ir.bind(p["cell_set"], "connectivity", np.array([0, 1, 2], np.int64))
    piece = tf.to_dataset(ir)[0]
    np.testing.assert_allclose(piece.positions(), points)


# -- Reader ------------------------------------------------------------------------------


def _layout_uniform(p, dims, origin, spacing, start=(0, 0, 0)):
    """An image block in the tack layout's IR, the one Fides' writer takes: the
    partition's own origin (the whole grid's moved by ``start``) and a structured
    entry."""
    g = p["geometry"]
    g["space/family"] = "H1"
    g["space/order"] = np.int32(1)
    v = g["values"]
    v["kind"] = "uniform"
    v["dtype"] = "float64"
    v["num_tuples"] = np.int64(np.prod(dims))
    v["num_components"] = np.int64(3)
    v["dims"].set(np.array(dims, np.int64))
    v["origin"].set(np.array(origin, np.float64) + np.array(start) * np.array(spacing))
    v["spacing"].set(np.array(spacing, np.float64))
    entry = p["cells"].append()
    entry["shape"] = "hexahedron"
    entry["structured/dims"].set(np.array(dims, np.int64))
    entry["structured/start"].set(np.array(start, np.int64))


def _layout_field(p, name, association, values):
    """A point (H1 of order 1) or cell (L2 of order 0) field in the tack layout's IR."""
    f = p["fields"].append()
    f["name"] = name
    if association == "points":
        f["space/family"] = "H1"
        f["space/order"] = np.int32(1)
        f["values"].set(np.asarray(values).reshape(-1).copy())
    else:
        f["space/family"] = "L2"
        f["space/order"] = np.int32(0)
        f["cell_blocks"].append()["values"].set(np.asarray(values).reshape(-1).copy())
    return f


def _write(path, steps=2):
    """A BP file of two uniform blocks over ``steps`` steps, each with its time, a point
    field and a cell field; the arrays it was written from, by step and block."""
    written = []
    writer = fides.Writer(str(path))
    for step in range(steps):
        node, keep = conduit.Node(), []
        for block in range(2):
            p = _partition(node)
            _layout_uniform(p, (4, 3, 2), (0, 0, 0), (0.5, 1, 2), start=(3 * block, 0, 0))
            keep.append((np.arange(24, dtype=np.float64) + 100 * block + 1000 * step,
                         np.arange(6, dtype=np.float32) + step))
            _layout_field(p, "temperature", "points", keep[-1][0])
            _layout_field(p, "pressure", "cells", keep[-1][1])
        writer.begin_step()
        writer.set_current_time(0.25 * step)
        writer.write(node)
        writer.end_step()
        written.append(keep)
    writer.close()
    return written


def test_reader_steps_times_and_fields(tmp_path):
    path = tmp_path / "grid.bp"
    written = _write(path)
    with tf.Reader(path) as reader:
        assert reader.number_of_steps == 2
        assert reader.number_of_blocks == 2
        assert reader.times == [0.0, 0.25]
        assert sorted(reader.fields) == [("pressure", "cells"), ("temperature", "points")]
        data = reader.read(1)
        assert len(data) == 2
        for block, piece in enumerate(data):
            assert piece.time == 0.25
            np.testing.assert_array_equal(piece.fields["temperature"].values.numpy(),
                                          written[1][block][0])
            np.testing.assert_array_equal(piece.fields["pressure"].values.numpy(),
                                          written[1][block][1])
            expected = _grid_points((4, 3, 2), (0, 0, 0), (0.5, 1, 2), (3 * block, 0, 0))
            np.testing.assert_allclose(piece.positions(), expected)
        only = reader.read(0, fields=["pressure"], blocks=[1])
        assert len(only) == 1 and list(only[0].fields) == ["pressure"]
        np.testing.assert_array_equal(only[0].fields["pressure"].values.numpy(), written[0][1][1])
        times = [data[0].time for data in reader]
        assert times == [0.0, 0.25]


def test_read_one_step(tmp_path):
    path = tmp_path / "grid.bp"
    _write(path, steps=1)
    data = tf.read(path)
    assert len(data) == 2 and data[0].time == 0.0


def test_arrays_outlive_the_reader(tmp_path):
    path = tmp_path / "grid.bp"
    written = _write(path, steps=1)
    data = tf.read(path)
    gc.collect()
    np.zeros(1 << 20).fill(7.0)                         # reuse what freed memory there is
    np.testing.assert_array_equal(data[1].fields["temperature"].values.numpy(), written[0][1][0])


def test_reader_from_a_conduit_source():
    model = """{"grid": {
      "data_sources": [{"name": "source", "type": "conduit"}],
      "coordinate_system": {"array": {"array_type": "uniform_point_coordinates",
        "dimensions": {"source": "variable_dimensions", "data_source": "source",
                       "variable": "density"},
        "origin": {"source": "array", "values": [0.0, 0.0, 0.0]},
        "spacing": {"source": "array", "values": [0.1, 0.1, 0.1]}}},
      "cell_set": {"cell_set_type": "structured",
        "dimensions": {"source": "variable_dimensions", "data_source": "source",
                       "variable": "density"}},
      "fields": [{"name": "density", "association": "points",
                  "array": {"array_type": "basic", "data_source": "source",
                            "variable": "density"}}],
      "variables": {"density": {"shape_path": "variables/density/shape",
                                "data_path": "variables/density/data"}}}}"""
    values = np.arange(24, dtype=np.float64)
    node = conduit.Node()
    node["variables/density/shape"].set(np.array([4, 3, 2], np.int64))
    node["variables/density/data"].set_external(values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = tf.read(model, {"source": node})
    piece = data[0]
    np.testing.assert_array_equal(piece.fields["density"].values.numpy(), values)
    np.testing.assert_allclose(piece.positions()[-1], [0.3, 0.2, 0.1])


def test_a_stream_is_read_step_by_step(tmp_path):
    path = tmp_path / "grid.bp"
    written = _write(path, steps=3)
    with tf.Reader(path, streaming=True) as reader:
        assert reader.times is None                  # a stream's steps come one at a time
        with pytest.raises(ValueError, match="a step at a time"):
            reader.read(1)
        steps = []
        for data in reader:
            steps.append(data[0].time)
            np.testing.assert_array_equal(data[1].fields["pressure"].values.numpy(),
                                          written[len(steps) - 1][1][1])
        assert steps == [0.0, 0.25, 0.5]
        assert reader.advance(wait=False) is False   # the end, not "not ready"


def test_a_file_is_not_advanced(tmp_path):
    path = tmp_path / "grid.bp"
    _write(path, steps=1)
    with tf.Reader(path) as reader, pytest.raises(ValueError, match="moves a stream"):
        reader.advance()
