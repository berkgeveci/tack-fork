# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``vtkTackMeshData``: higher-order Tack datasets between Tack's VTK algorithms, held
whole. Each result is the Tack function's called directly, through VTK's own copying
(``vtkPassThrough`` does what ParaView's post filter does: ``NewInstance`` and
``ShallowCopy``). Needs a VTK with ``vtkPythonDataObject``."""

import warnings

import numpy as np
import pytest

import tack
import tack.dataset as td

vtk = pytest.importorskip("vtkmodules.all")
from tack.interop.vtk import algorithms as ta
from tack.interop.vtk import dataset_to_vtk, mesh_data

if not mesh_data.available():
    pytest.skip("this VTK has no vtkPythonDataObject", allow_module_level=True)

from tack.interop.vtk.mesh_data import vtkTackMeshData

pytestmark = pytest.mark.quick


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


@tack.func
def _cubic(x):
    return x[0] * x[0] * x[1] - 0.5 * x[2] * x[2] * x[2] + x[0] * x[1] * x[2]


def _data():
    """Hexahedra of unequal sizes with a cubic field ``u`` in ``H1`` of order 3."""
    grid = td.rectilinear_grid([0, 0.5, 1.2, 2], [0, 1, 1.5, 1.9], [0, 0.7, 1.0],
                               dtype=tack.f64)
    data = td.extract_cells(grid, np.arange(grid.num_cells))
    data.fields["u"] = td.interpolate(data, _cubic, td.H1(data, order=3))
    return data


def _producer(data):
    producer = vtk.vtkTrivialProducer()
    producer.SetOutput(vtkTackMeshData(data))
    return producer


def _quiet(run):
    """``run()`` with VTK's error output off: for refusals the test expects."""
    vtk.vtkObject.GlobalWarningDisplayOff()
    try:
        return run()
    finally:
        vtk.vtkObject.GlobalWarningDisplayOn()


def test_an_l2_field_goes_between_filters_whole():
    data = _data()
    project = ta.Project(field="u", to="L2:2", name="v")
    passing = vtk.vtkPassThrough()
    integrate = ta.Integrate(fields=["v"])
    out = (_producer(data) >> project >> passing >> integrate)()
    # The L2 field reached Integrate: what VTK could not have held between them.
    expected = td.project(data, "u", td.L2(data, order=2))
    with_v = td.DataSet(data.topology, data.geometry, fields={"v": expected})
    integral = td.integrate(with_v, fields=["v"]).values["v"]
    got = out.GetCellData().GetArray("v").GetValue(0)
    assert got == pytest.approx(float(integral), rel=1e-14)
    # Project's output holds the input's topology, and the copy VTK made between
    # the filters holds Project's dataset itself: nothing converted.
    made = project.GetOutputDataObject(0)
    copied = passing.GetOutputDataObject(0)
    assert type(made) is vtkTackMeshData and type(copied) is vtkTackMeshData
    assert made is not copied
    assert made.dataset.topology is data.topology
    assert copied.dataset is made.dataset
    np.testing.assert_array_equal(made.dataset.fields["v"].values.numpy(),
                                  expected.values.numpy())


def test_a_reduction_of_every_field_takes_fields_vtk_cannot_hold():
    # Integrate without fields= reduces every field, as ParaView's panel runs it.
    data = _data()
    data.fields["v"] = td.project(data, "u", td.L2(data, order=2))
    out = (_producer(data) >> ta.Integrate())()
    expected = td.integrate(data, fields=["u", "v"]).values
    assert out.GetPointData().GetArray("u").GetValue(0) == pytest.approx(
        float(expected["u"]), rel=1e-14)
    assert out.GetCellData().GetArray("v").GetValue(0) == pytest.approx(
        float(expected["v"]), rel=1e-14)


def test_a_filter_that_keeps_higher_order_cells_gives_mesh_data():
    data = _data()
    value = float(np.median(data.fields["u"].values.numpy()))
    out = (_producer(data) >> ta.Clip(by="u", value=value) >> vtk.vtkPassThrough())()
    assert type(out) is vtkTackMeshData
    expected = td.clip(data, "u", value)
    got = out.dataset
    assert type(got) is type(expected)
    pieces = got if isinstance(got, td.PartitionedDataSet) else [got]
    wanted = expected if isinstance(expected, td.PartitionedDataSet) else [expected]
    assert [p.num_cells for p in pieces] == [p.num_cells for p in wanted]
    # The cells kept whole keep their cubic field.
    assert any(isinstance(p.fields["u"].space, td.H1) and p.fields["u"].space.order == 3
               for p in pieces)


def test_mesh_data_in_gives_mesh_data_out():
    # Whatever the result's orders: a contour is linear, and stays Tack's.
    data = _data()
    value = float(np.median(data.fields["u"].values.numpy()))
    out = (_producer(data) >> ta.Contour(field="u", value=value) >> vtk.vtkPassThrough())()
    assert type(out) is vtkTackMeshData
    assert out.dataset.num_cells == td.contour(data, "u", value).num_cells
    out = (_producer(data) >> ta.Subdivide(level=2) >> ta.FromMeshData())()
    assert isinstance(out, vtk.vtkUnstructuredGrid)
    assert out.GetNumberOfCells() == td.subdivide(data, 2).num_cells


def test_a_collection_of_mesh_data_goes_through_tack_filters():
    # A collection holds Tack's data as a partitioned dataset of one vtkTackMeshData
    # each (as TackFidesReader gives a data model's finite-element datasets): a
    # filter runs on each, and its results stay Tack's, beside VTK's own datasets.
    data = _data()
    value = float(np.median(data.fields["u"].values.numpy()))
    collection = vtk.vtkPartitionedDataSetCollection()
    for i in range(2):
        part = vtk.vtkPartitionedDataSet()
        part.SetPartition(0, vtkTackMeshData(td.PartitionedDataSet([data])))
        collection.SetPartitionedDataSet(i, part)
    grid = vtk.vtkPartitionedDataSet()
    grid.SetPartition(0, dataset_to_vtk(data))
    collection.SetPartitionedDataSet(2, grid)
    contour = ta.Contour(field="u", value=value)
    contour.SetInputDataObject(collection)
    contour.Update()
    out = contour.GetOutputDataObject(0)
    expected = td.contour(data, "u", value).num_cells
    for i in range(2):
        leaf = out.GetPartitionedDataSet(i).GetPartitionAsDataObject(0)
        assert type(leaf) is vtkTackMeshData
        assert leaf.dataset[0].num_cells == expected
    assert isinstance(out.GetPartitionedDataSet(2).GetPartition(0), vtk.vtkDataSet)
    gradients = ta.Gradients(field="u")
    gradients.SetInputDataObject(collection)
    gradients.Update()
    leaf = gradients.GetOutputDataObject(0).GetPartitionedDataSet(0).GetPartitionAsDataObject(0)
    assert "gradient" in leaf.dataset[0].fields


def test_outputs_are_the_objects_request_data_object_made():
    """No output takes another's place when its filter runs: each type follows from
    the input's type and the parameters, so a consumer that copied an output in its
    own RequestDataObject (vtkPassThrough, ParaView's post filter) is right on the
    first update, with no help from VTK's executive."""
    grid = dataset_to_vtk(_data(), higher_order=True)
    value = float(np.median(np.asarray(grid.point_data["u"])))
    to_fe, clip, contour = ta.ToMeshData(), ta.Clip(by="u", value=value), ta.Contour(
        field="u", value=value)
    convert, passing = ta.FromMeshData(), vtk.vtkPassThrough()
    pipeline = grid >> to_fe >> clip >> contour >> convert >> passing
    passing.UpdateDataObject()
    made = [a.GetOutputDataObject(0) for a in (to_fe, clip, contour, convert, passing)]
    out = pipeline()
    assert [a.GetOutputDataObject(0) for a in (to_fe, clip, contour, convert, passing)] \
        == made
    assert isinstance(out, vtk.vtkUnstructuredGrid)
    assert out.GetNumberOfCells() > 0


def test_lagrange_cells_become_mesh_data_and_back():
    data = _data()
    grid = dataset_to_vtk(data, higher_order=True)
    fe = (grid >> ta.ToMeshData())()
    assert type(fe) is vtkTackMeshData
    field = fe.dataset.fields["u"]
    assert isinstance(field.space, td.H1) and field.space.order == 3
    back = (fe >> ta.FromMeshData())()
    assert isinstance(back, vtk.vtkUnstructuredGrid)
    assert back.GetNumberOfPoints() == grid.GetNumberOfPoints()
    np.testing.assert_allclose(np.asarray(back.point_data["u"]),
                               np.asarray(grid.point_data["u"]), rtol=0, atol=1e-12)


def test_from_mesh_data_names_the_fields_vtk_cannot_hold():
    # One warning per reason: why VTK has no place for the fields, and for L2 fields
    # how to keep them.
    data = _data()
    data.fields["v"] = td.project(data, "u", td.L2(data, order=2))
    data.fields["w"] = td.project(data, "u", td.L2(data, order=2))
    faces = data.topology.faces().num_faces
    data.fields["f"] = td.Field(td.Values(data, on="faces"), tack.zeros((faces,), tack.f64))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = (_producer(data) >> ta.FromMeshData())()
    assert "u" in out.point_data.keys()
    messages = sorted(str(w.message) for w in caught)
    assert len(messages) == 2, messages
    assert messages[0].startswith("FromMeshData: left out 'f': it is on faces, ")
    assert messages[1].startswith("FromMeshData: left out 'v', 'w': they are in L2, ")
    assert "Project(field='v', to='H1:2')" in messages[1]
    # The advice works: projected to H1, the field goes to VTK.
    projected = ta.Project(field="v", to="H1:2", name="v_h1")
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        out = (_producer(data) >> projected >> ta.FromMeshData())()
    assert "v_h1" in out.point_data.keys()


def test_pieces_stay_one_object():
    pieces = td.split(td.uniform_grid((5, 4, 3), dtype=tack.f64), 2)
    for piece in pieces:
        piece.fields["u"] = td.interpolate(piece, _cubic, td.H1(piece, order=3))
    fe = (_producer(pieces) >> ta.Project(field="u", to="L2:1", name="v")
          >> vtk.vtkPassThrough())()
    assert isinstance(fe.dataset, td.PartitionedDataSet)
    assert len(fe.dataset) == len(pieces)
    for got, piece in zip(fe.dataset, pieces):
        expected = td.project(piece, "u", td.L2(piece, order=1))
        np.testing.assert_array_equal(got.fields["v"].values.numpy(),
                                      expected.values.numpy())


def test_from_mesh_data_of_pieces_gives_one_grid():
    # Images too: the pieces' points and cells one after another, none merged.
    pieces = vtk.vtkPartitionedDataSet()
    for voi in [(0, 4, 0, 4, 0, 4), (4, 8, 0, 4, 0, 4)]:
        pieces.append(vtk.vtkExtractVOI(voi=voi)(vtk.vtkRTAnalyticSource(
            whole_extent=(0, 8, 0, 4, 0, 4))()))
    convert = ta.FromMeshData()
    out = (pieces >> ta.ToMeshData() >> convert)()
    assert isinstance(out, vtk.vtkUnstructuredGrid)
    first, second = (pieces.GetPartition(i) for i in range(2))
    assert out.GetNumberOfCells() == first.GetNumberOfCells() + second.GetNumberOfCells()
    assert out.GetNumberOfPoints() == first.GetNumberOfPoints() + second.GetNumberOfPoints()
    np.testing.assert_array_equal(
        np.asarray(out.point_data["RTData"])[first.GetNumberOfPoints():],
        np.asarray(second.point_data["RTData"]))
    assert isinstance(convert.GetOutputDataObject(0), vtk.vtkUnstructuredGrid)


def test_from_mesh_data_refuses_higher_orders_it_cannot_write():
    """Higher-order cells VTK's grid is not given are an error, not linear cells
    unasked: here hexahedra beside tetrahedra, which are written a family at a
    time. higher_order=False writes them linear."""
    mixed = td.DataSet(td.UnstructuredTopology(
        np.array([10, 12], np.uint8), np.array([0, 4, 12]),
        np.array([0, 1, 2, 4, 0, 1, 3, 2, 4, 5, 7, 6])),
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1.0]]))
    linear = td.Field(td.H1(mixed), tack.arange(8, dtype=tack.f64))
    mixed.fields["u"] = td.project(mixed, linear, td.H1(mixed, order=2))
    producer, convert = _producer(mixed), ta.FromMeshData()
    convert.SetInputConnection(producer.GetOutputPort())
    _quiet(convert.Update)
    assert isinstance(convert.error, ValueError)
    assert str(convert.error).startswith(
        "FromMeshData: order 2 on Hexahedron, Tetra cells together")
    assert "higher_order=False" in str(convert.error)
    convert.higher_order = False
    convert.Update()
    assert convert.error is None
    assert convert.GetOutputDataObject(0).GetNumberOfCells() == 2


def test_a_higher_order_clip_of_vtk_data_gives_one_grid():
    """VTK data in, VTK data out: a clip of VTK's Lagrange cells by a higher-order
    field gives Tack two parts, the cells kept whole and the cut ones, which come back
    as one unstructured grid, the whole cells still Lagrange cells."""
    data = _data()
    grid = dataset_to_vtk(data, higher_order=True)
    value = float(np.median(np.asarray(grid.point_data["u"])))
    clip = ta.Clip(by="u", value=value)
    out = (grid >> clip >> vtk.vtkPassThrough())()
    assert isinstance(out, vtk.vtkUnstructuredGrid) and clip.error is None
    whole, part = td.clip(td.extract_cells(data, np.arange(data.num_cells)), "u", value)
    assert out.GetNumberOfCells() == whole.num_cells + part.num_cells
    types = {out.GetCellType(i) for i in range(out.GetNumberOfCells())}
    assert vtk.VTK_LAGRANGE_HEXAHEDRON in types and vtk.VTK_TETRA in types


def test_vtk_filters_refuse_mesh_data():
    # The producer held: a port does not keep its producer alive.
    producer, surface = _producer(_data()), vtk.vtkDataSetSurfaceFilter()
    surface.SetInputConnection(producer.GetOutputPort())
    _quiet(surface.Update)
    assert surface.GetOutput().GetNumberOfCells() == 0


def test_a_failed_run_leaves_no_dataset():
    producer, project = _producer(_data()), ta.Project(field="u", to="L2:2", name="v")
    project.SetInputConnection(producer.GetOutputPort())
    project.Update()
    assert project.GetOutputDataObject(0).dataset is not None
    project.field = "missing"
    _quiet(project.Update)
    assert project.error is not None
    assert project.GetOutputDataObject(0).dataset is None


def test_memory_size_counts_the_dataset():
    data = _data()
    fe = vtkTackMeshData(data)
    assert fe.GetActualMemorySize() >= data.fields["u"].values.nbytes // 1024
    assert vtkTackMeshData().GetActualMemorySize() < fe.GetActualMemorySize()


def test_print_shows_the_dataset_under_vtks_lines():
    # vtkPythonDataObject's PrintSelf writes what OnPrintSelf gives, at its indentation.
    data = _data()
    fe = vtkTackMeshData(data)
    text = str(fe)
    assert text.startswith("vtkTackMeshData (")
    shown = text[text.index("  Dataset: DataSet\n"):].rstrip("\n").split("\n")
    assert shown[1:3] == ["    Cells: 18", "    Points: 48"]
    count = tack.arrays.size_of(data.fields["u"].values)
    assert f"      u: H1(order=3, basis='gauss_lobatto'), {count} x f64, stored" in shown
    assert repr(fe) == f"<vtkTackMeshData {data!r}>"
    assert "  Dataset: none\n" in str(vtkTackMeshData())
    # Pieces, and the copies on other devices a filter made.
    pieces = td.split(td.rectilinear_grid([0, 1, 2, 3], [0, 1], [0, 1], dtype=tack.f64), (3, 1, 1))
    fe = vtkTackMeshData(pieces)
    fe.on(tack.device("cpu", num_threads=1))
    lines = fe.OnPrintSelf("  ").rstrip("\n").split("\n")
    assert lines[:2] == ["  Dataset: PartitionedDataSet", "    Partitions: 3"]
    assert lines[-1].startswith("  Copies On: cpu")


def test_pieces_go_to_a_filters_device():
    # A filter given a device moves FE pieces there piece by piece (on() moved a
    # PartitionedDataSet as one, which has no to_device).
    grid = td.rectilinear_grid([0, 0.5, 1.2, 2], [0, 1, 1.5], [0, 0.7], dtype=tack.f64)
    grid.fields["u"] = td.interpolate(grid, _cubic, td.H1(grid, order=3))
    pieces = td.split(grid, (3, 1, 1))
    device = tack.device("cpu", num_threads=1)
    out = (_producer(pieces) >> ta.Integrate(fields=["u"], device=device))()
    expected = float(td.integrate(pieces, fields=["u"]).values["u"])
    assert out.GetPointData().GetArray("u").GetValue(0) == pytest.approx(expected, rel=1e-14)
