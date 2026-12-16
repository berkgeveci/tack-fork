# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for tack.interop.vtk.fides_reader: Fides data in a VTK pipeline.

A regular data model gives VTK's data (checked against the arrays it was written
from: extents, steps, pieces, field selection, named datasets); a finite-element
one gives a ``vtkTackMeshData`` that Tack's VTK algorithms take and
``FromMeshData`` turns into VTK cells. The data are made in the tests (BP files
written with Fides' writer, Conduit nodes).
"""

import json

import numpy as np
import pytest

from tack.runtime.dispatch import env_flag

try:
    import conduit
    import fides
    from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

    from tack.interop.vtk.fides_reader import TackFidesReader, is_finite_element
except ImportError:
    if env_flag("TACK_REQUIRE_FIDES"):
        raise
    TackFidesReader = None

pytestmark = pytest.mark.skipif(TackFidesReader is None,
                                reason="needs Fides' Python bindings and VTK")


def _mesh_data():
    from tack.interop.vtk.mesh_data import available

    if not available():
        pytest.skip("needs a VTK with vtkPythonDataObject (VTK master)")


def test_is_finite_element(tmp_path):
    assert is_finite_element('{"finite_element": {"data_sources": []}}')
    assert not is_finite_element('{"grid": {"data_sources": []}}')
    assert is_finite_element(json.dumps({"m": {"datasets": [
        {"name": "a", "data_set": {}}, {"name": "b", "finite_element": {}}]}}))
    tack_layout = {"geometry": {}, "cells": [], "fields": []}
    assert is_finite_element(json.dumps({"mesh": tack_layout}))
    assert is_finite_element(json.dumps({"m": {"datasets": [
        {"name": "a", "data_set": {"coordinate_system": {}}},
        {"name": "b", "data_set": tack_layout}]}}))
    path = tmp_path / "model.json"
    path.write_text('{"finite_element": {}}')
    assert is_finite_element(path)
    assert not is_finite_element(tmp_path / "run.bp")
    with pytest.raises(ValueError, match="not JSON"):
        is_finite_element("{oops")


def test_a_regular_model_gives_vtk_data(tmp_path):
    from test_fides_interop import _write

    path = tmp_path / "grid.bp"
    written = _write(path)
    reader = TackFidesReader()
    reader.SetFileName(path)
    reader.UpdateInformation()
    assert reader.GetOutputInformation(0).Get(SDDP.TIME_STEPS()) == (0.0, 0.25)
    reader.UpdateTimeStep(0.25)
    out = reader.GetOutputDataObject(0)
    assert out.GetClassName() == "vtkPartitionedDataSet" and out.GetNumberOfPartitions() == 2
    assert out.GetInformation().Get(out.DATA_TIME_STEP()) == 0.25
    for block in range(2):
        image = out.GetPartition(block)
        assert image.GetClassName() == "vtkImageData"
        assert image.GetExtent() == (3 * block, 3 * block + 3, 0, 2, 0, 1)
        assert image.GetSpacing() == (0.5, 1.0, 2.0)
        temperature = np.asarray(image.GetPointData().GetArray("temperature"))
        np.testing.assert_array_equal(temperature, written[1][block][0])
        pressure = np.asarray(image.GetCellData().GetArray("pressure"))
        np.testing.assert_array_equal(pressure, written[1][block][1])


def test_pieces_and_field_selection(tmp_path):
    from test_fides_interop import _write

    path = tmp_path / "grid.bp"
    written = _write(path, steps=1)
    reader = TackFidesReader()
    reader.SetFileName(path)
    reader.UpdateInformation()
    selection = reader.GetPointDataArraySelection()
    assert sorted(selection.GetArrayName(i) for i in range(selection.GetNumberOfArrays())) == \
        ["pressure", "temperature"]
    selection.DisableArray("pressure")
    reader.UpdatePiece(1, 2, 0)
    out = reader.GetOutputDataObject(0)
    assert out.GetNumberOfPartitions() == 1
    image = out.GetPartition(0)
    assert image.GetExtent()[:2] == (3, 6)
    assert image.GetCellData().GetArray("pressure") is None
    np.testing.assert_array_equal(np.asarray(image.GetPointData().GetArray("temperature")),
                                  written[0][1][0])


def _variable(node, keep, name, values):
    values = np.ascontiguousarray(values)
    keep.append(values)
    node[f"variables/{name}/shape"].set(np.array(values.shape, np.int64))
    node[f"variables/{name}/data"].set_external(values.reshape(-1))


def _uniform_body(variable):
    dims = {"source": "variable_dimensions", "data_source": "source", "variable": variable}
    return {"coordinate_system": {"array": {
                "array_type": "uniform_point_coordinates", "dimensions": dims,
                "origin": {"source": "array", "values": [0.0, 0.0, 0.0]},
                "spacing": {"source": "array", "values": [1.0, 1.0, 1.0]}}},
            "cell_set": {"cell_set_type": "structured", "dimensions": dims},
            "fields": [{"name": variable, "association": "points",
                        "array": {"array_type": "basic", "data_source": "source",
                                  "variable": variable}}]}


def test_datasets_give_a_named_collection():
    node, keep = conduit.Node(), []
    _variable(node, keep, "a", np.arange(8, dtype=np.float64).reshape(2, 2, 2))
    _variable(node, keep, "b", np.arange(27, dtype=np.float64).reshape(3, 3, 3))
    model = {"two": {"data_sources": [{"name": "source", "type": "conduit"}],
                     "datasets": [{"name": "small", "data_set": _uniform_body("a")},
                                  {"name": "large", "data_set": _uniform_body("b")}]}}
    reader = TackFidesReader()
    reader.SetDataModel(json.dumps(model))
    reader.SetDataSourceNode("source", node)
    reader.Update()
    out = reader.GetOutputDataObject(0)
    assert out.GetClassName() == "vtkPartitionedDataSetCollection"
    assert out.GetNumberOfPartitionedDataSets() == 2
    names = [out.GetMetaData(i).Get(out.NAME()) for i in range(2)]
    assert names == ["small", "large"]
    assert out.GetPartitionedDataSet(1).GetPartition(0).GetNumberOfPoints() == 27


def _finite_element_reader():
    from test_fides_finite_element import _blocks, _Producer

    points, blocks, mixed = _blocks()
    producer = _Producer(points, blocks)
    producer.meta("fields/t/space/family", "H1")
    producer.meta("fields/t/space/order", 1)
    producer.meta("fields/t/values", producer.variable("t", points[:, 0] + points[:, 2]))
    reader = TackFidesReader()
    reader.SetDataModel(_Producer.SCHEMA)
    reader.SetDataSourceNode("source", producer.node)
    return reader, producer, mixed


def test_a_finite_element_model_gives_tack_data():
    _mesh_data()
    reader, producer, mixed = _finite_element_reader()
    reader.Update()
    out = reader.GetOutputDataObject(0)
    assert type(out).__name__ == "vtkTackMeshData"
    data = out.dataset[0]
    assert data.num_cells == mixed.num_cells
    rows = producer.keep["b0_rows"]
    assert data.topology.groups()[0].args[0]._buffer.address == rows.ctypes.data


def test_the_tack_layout_gives_tack_data():
    """A body with geometry, cells and fields (Fides' tack layout) gives a
    vtkTackMeshData, whose rows are the producer's memory."""
    _mesh_data()
    from test_fides_tack_layout import _cube_data, _supported

    if not _supported():
        pytest.skip("needs Fides with the tack layout")
    d, blocks, twin, cells = _cube_data()
    schema = {"mesh": {"data_sources": [{"name": "source", "type": "conduit"}],
                       "geometry": {"space": {"family": "H1", "order": 1}, "values": "points"},
                       "cells": cells, "fields": []}}
    reader = TackFidesReader()
    reader.SetDataModel(json.dumps(schema))
    reader.SetDataSourceNode("source", d.node)
    reader.Update()
    out = reader.GetOutputDataObject(0)
    assert type(out).__name__ == "vtkTackMeshData"
    data = out.dataset[0]
    assert data.num_cells == twin.num_cells
    rows = d.arrays["hexes/connectivity"][0]
    assert data.topology.groups()[0].args[0]._buffer.address == rows.ctypes.data


def test_tack_filters_take_it_and_vtk_gets_cells():
    _mesh_data()
    from tack.interop.vtk.algorithms import Contour, FromMeshData

    reader, _, mixed = _finite_element_reader()
    cells = FromMeshData()
    cells.SetInputConnection(reader.GetOutputPort())
    cells.Update()
    grid = cells.GetOutputDataObject(0)
    assert grid.GetClassName() == "vtkUnstructuredGrid"
    assert grid.GetNumberOfCells() == mixed.num_cells
    assert grid.GetPointData().GetArray("t") is not None
    contour = Contour(value=[0.75])
    contour.SetInputConnection(reader.GetOutputPort())
    contour.SetInputArrayToProcess(0, 0, 0, 0, "t")
    contour.Update()
    surface = contour.GetOutputDataObject(0)
    assert type(surface).__name__ == "vtkTackMeshData"            # Tack's data stay Tack's
    assert surface.dataset[0].num_cells > 0


def test_vtk_output_shares_the_ir_memory():
    """Through Tack to VTK, nothing is copied: points, fields, and the connectivity of
    cells of one shape (beside VTK's affine offsets)."""
    from tack.interop import fides as tf
    from tack.interop.vtk import dataset_to_vtk

    ir = fides.IR()
    p = ir.add_partition(ir.add_item())
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float64)
    connectivity = np.array([0, 1, 2, 1, 3, 2], np.int64)
    temperature = np.array([1.0, 2.0, 3.0, 4.0])
    p["coordinate_system/type"] = "array"
    ir.bind(p["coordinate_system"], "values", points)
    p["cell_set/type"] = "single_type"
    p["cell_set/shape"] = "triangle"
    p["cell_set/verts_per_cell"] = np.int32(3)
    ir.bind(p["cell_set"], "connectivity", connectivity)
    f = p["fields"].append()
    f["name"] = "temperature"
    f["association"] = "points"
    ir.bind(f, "values", temperature)
    grid = dataset_to_vtk(tf.to_dataset(ir), copy=False).GetPartition(0)

    def address(vtk_array):
        return np.asarray(vtk_array).__array_interface__["data"][0]

    def bound(path):
        return np.asarray(ir.array("items/0/partitions/0/" + path)).__array_interface__["data"][0]

    assert address(grid.GetPoints().GetData()) == bound("coordinate_system/values")
    assert address(grid.GetCells().GetConnectivityArray()) == bound("cell_set/connectivity")
    assert address(grid.GetPointData().GetArray("temperature")) == bound("fields/0/values")
    assert grid.GetNumberOfCells() == 2


def test_a_stream_through_prepare_next_step(tmp_path):
    from test_fides_interop import _write

    path = tmp_path / "grid.bp"
    written = _write(path, steps=3)
    reader = TackFidesReader()
    reader.SetFileName(path)
    reader.StreamStepsOn()
    reader.UpdateInformation()
    assert not reader.GetOutputInformation(0).Has(SDDP.TIME_STEPS())
    seen = []
    while True:
        reader.PrepareNextStep()
        if reader.GetNextStepStatus() != TackFidesReader.OK:
            break
        assert reader.GetTimeOfCurrentStep() == 0.25 * len(seen)
        reader.Update()
        out = reader.GetOutputDataObject(0)
        seen.append(out.GetInformation().Get(out.DATA_TIME_STEP()))
        pressure = out.GetPartition(1).GetCellData().GetArray("pressure")
        np.testing.assert_array_equal(np.asarray(pressure), written[len(seen) - 1][1][1])
    assert seen == [0.0, 0.25, 0.5]
    assert reader.GetNextStepStatus() == TackFidesReader.EndOfStream


def test_a_model_of_finite_element_and_regular_datasets():
    """Each dataset a partitioned dataset of its own kind, named: Tack's data for the
    finite-element ones, VTK's for the regular one; Tack's filters run on each."""
    _mesh_data()
    from test_fides_finite_element import _blocks, _Producer

    from tack.interop.vtk.algorithms import Contour

    points, blocks, mixed = _blocks()
    producers = {}
    for name, shift in (("a", 0.0), ("b", 5.0)):
        producers[name] = _Producer(points + shift, blocks)
        producers[name].meta("fields/t/space/family", "H1")
        producers[name].meta("fields/t/space/order", 1)
        producers[name].meta("fields/t/values",
                             producers[name].variable("t", points[:, 0].copy()))
    grid, keep = conduit.Node(), []
    _variable(grid, keep, "t", np.arange(8, dtype=np.float64).reshape(2, 2, 2) / 7)
    body = json.loads(json.dumps(_uniform_body("t")).replace('"data_source": "source"',
                                                             '"data_source": "grid"'))
    model = {"m": {"data_sources": [{"name": n, "type": "conduit"} for n in ("a", "b", "grid")],
                   "datasets": [{"name": "solid", "finite_element": {"mesh": {"data_source": "a"}}},
                                {"name": "fluid", "finite_element": {"mesh": {"data_source": "b"}}},
                                {"name": "probe", "data_set": body}]}}
    reader = TackFidesReader()
    reader.SetDataModel(json.dumps(model))
    for name, producer in producers.items():
        reader.SetDataSourceNode(name, producer.node)
    reader.SetDataSourceNode("grid", grid)
    reader.Update()
    out = reader.GetOutputDataObject(0)
    assert out.GetClassName() == "vtkPartitionedDataSetCollection"
    leaves = [out.GetPartitionedDataSet(i).GetPartitionAsDataObject(0) for i in range(3)]
    assert [out.GetMetaData(i).Get(out.NAME()) for i in range(3)] == ["solid", "fluid", "probe"]
    assert [type(leaf).__name__ for leaf in leaves[:2]] == ["vtkTackMeshData"] * 2
    assert leaves[2].IsA("vtkImageData")
    np.testing.assert_allclose(leaves[1].dataset[0].positions(), points + 5.0)
    contour = Contour(field="t", value=[0.5])
    contour.SetInputConnection(reader.GetOutputPort())
    contour.Update()
    result = contour.GetOutputDataObject(0)
    for i in range(2):
        leaf = result.GetPartitionedDataSet(i).GetPartitionAsDataObject(0)
        assert type(leaf).__name__ == "vtkTackMeshData" and leaf.dataset[0].num_cells > 0
    assert result.GetPartitionedDataSet(2).GetPartition(0).GetNumberOfCells() > 0
