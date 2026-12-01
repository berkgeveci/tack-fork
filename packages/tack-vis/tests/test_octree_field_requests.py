# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Field requests in VTK pipelines (``octree_data``'s "Field requests"): the lazy
octree reader tells what each step holds before reading, and reads only the
fields its consumers ask for, as an integer request key VTK carries upstream."""

import numpy as np
import pytest
from test_octree_filters import _with_field
from test_octree_topology import CASES

import tack
from tack.dataset import octree_io

pytest.importorskip("adios2")
od = pytest.importorskip("tack.interop.vtk.octree_data")
if od.available() or od.request_unavailable():
    pytest.skip(od.available() or od.request_unavailable(), allow_module_level=True)

from vtkmodules.vtkCommonExecutionModel import (
    vtkStreamingDemandDrivenPipeline as SDDP,
)


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


@pytest.fixture
def steps(tmp_path):
    """A directory of two steps of an octree with fields ``s`` and ``t``."""
    octree = _with_field(CASES[1][1]())
    for k, scale in enumerate((1.0, 3.0)):
        octree.fields["t"] = tack.array(np.nan_to_num(octree.fields["s"].numpy()) * scale)
        octree_io.write_octree(tmp_path / f"step_{10 * (k + 1):03d}.bp", octree, blocks=2,
                               fields=["s", "t"])
    return tmp_path


@pytest.fixture
def reads(monkeypatch):
    """The fields each host read took, in order."""
    taken = []
    real = octree_io.read_host

    def counted(path, fields=None, *args, structure=True, **kwargs):
        taken.append((tuple(fields) if fields is not None else None, structure))
        return real(path, fields, *args, structure=structure, **kwargs)

    monkeypatch.setattr(octree_io, "read_host", counted)
    return taken


def _reader(path):
    reader = od.TackOctreeLazyReader()
    reader.file_name = str(path)
    return reader


def _update(algorithm, names=None, time=None):
    algorithm.UpdateInformation()
    info = algorithm.GetOutputInformation(0)
    if names is not None:
        od.request_fields(info, names)
    if time is not None:
        info.Set(SDDP.UPDATE_TIME_STEP(), time)
    algorithm.Update()
    return od.vtkTackOctreeDataSet.GetData(info)


def test_the_information_tells_the_fields_before_anything_is_read(steps, reads):
    reader = _reader(steps)
    reader.UpdateInformation()
    info = reader.GetOutputInformation(0)
    assert reads == []
    available = od.available_fields(info)
    assert list(available) == ["s", "t"]
    later = od.available_fields(info, time=20.0)
    assert later["t"][1] == pytest.approx(3 * od.available_fields(info, time=10.0)["t"][1])
    found = od.pieces(info)
    assert list(found["time"]) == [10.0, 10.0, 20.0, 20.0]   # two pieces a step
    assert found["bounds"].shape == (4, 6) and found["nodes"].sum() > 0


def test_nothing_asked_reads_the_structure_alone(steps, reads):
    """An output executed with no request (a surface drawn in one color) gets the
    octree's geometry, no field; nothing executes the reader for an output nobody
    shows."""
    data = _update(_reader(steps))
    assert data.dataset is not None and data.dataset.num_nodes > 0
    assert data.dataset.fields == {} and reads == [((), True)]


def test_only_the_fields_asked_for_are_read(steps, reads):
    reader = _reader(steps)
    data = _update(reader, ["t"])
    assert list(data.dataset.fields) == ["t"] and reads == [(("t",), True)]
    _update(reader, ["t"])                           # the same request: not again
    assert len(reads) == 1
    data = _update(reader, ["s", "t"])               # another: the new field alone
    assert sorted(data.dataset.fields) == ["s", "t"] and reads[-1] == (("s",), False)
    data = _update(reader, ["t"], time=20.0)         # another step: its structure too
    assert reads[-1] == (("t",), True)
    data = _update(reader, ["s"], time=10.0)         # back to a step read: kept
    assert len(reads) == 3 and list(data.dataset.fields) == ["s"]
    data = _update(reader, ["nope"])                 # not the file's: not its to give
    assert len(reads) == 3 and data.dataset.fields == {}


def test_the_cache_is_bounded(steps, reads):
    reader = _reader(steps)
    _update(reader, ["s", "t"], time=10.0)
    one_step = reader.cached_bytes
    assert one_step > 0
    reader.cache_bytes = one_step                    # room for one step
    _update(reader, ["s", "t"], time=20.0)
    assert reader.cached_bytes <= one_step * 1.01
    _update(reader, ["s", "t"], time=10.0)           # dropped: read again
    assert reads[-1] == (("s", "t"), True) and len(reads) == 3
    reader.cache_bytes = 0                           # nothing kept
    assert reader.cached_bytes == 0
    _update(reader, ["s"], time=20.0)
    _update(reader, ["s"], time=10.0)
    assert len(reads) == 5
    reader.cache_bytes = 1 << 30
    reader.release()
    assert reader.cached_bytes == 0


def test_requests_pass_through_filters_that_do_not_know_them(steps, reads):
    reader = _reader(steps)                           # held: a port does not own its producer
    depth = od.TackOctreeLimitDepth(depth=1)
    depth.SetInputConnection(reader.GetOutputPort())
    depth.UpdateInformation()
    assert list(od.available_fields(depth.GetOutputInformation(0))) == ["s", "t"]
    data = _update(depth, ["s"])
    assert list(data.dataset.fields) == ["s"] and reads == [(("s",), True)]
    assert _update(depth).dataset is not None         # the request stays as it was
    other = _reader(steps)
    empty = od.TackOctreeLimitDepth(depth=1)
    empty.SetInputConnection(other.GetOutputPort())
    assert _update(empty).dataset.fields == {}        # nothing asked: the structure


def test_a_filter_adds_the_field_it_needs(steps, reads):
    reader = _reader(steps)
    threshold = od.TackOctreeThreshold(field="s", lower=0.2, upper=10.0)
    threshold.SetInputConnection(reader.GetOutputPort())
    data = _update(threshold, ["t"])
    assert sorted(data.dataset.fields) == ["s", "t"] and reads == [(("s", "t"), True)]
    other = _reader(steps)
    contour = od.TackOctreeContour(field="t", value=0.5)
    contour.SetInputConnection(other.GetOutputPort())
    contour.UpdateInformation()
    contour.Update()                                  # nothing asked of it but its field
    assert reads[-1] == (("t",), True)


def test_a_filter_without_a_field_waits_for_one(steps, reads):
    """On a reader that reads on request, a filter with no field asks for none and
    computes nothing: no field is chosen for it (which would be read and computed).
    Its input, the structure, is read when it is updated (shown)."""
    reader = _reader(steps)
    contour = od.TackOctreeContour(value=0.5)
    contour.SetInputConnection(reader.GetOutputPort())
    contour.UpdateInformation()
    contour.Update()                                  # its input: the structure alone
    assert reads == [((), True)] and contour.GetOutputDataObject(0).GetNumberOfPoints() == 0
    contour.field = "t"
    contour.Modified()
    contour.Update()
    assert reads == [((), True), (("t",), False)]
    assert contour.GetOutputDataObject(0).GetNumberOfPoints() > 0


def test_a_contour_says_its_fields_are_on_points(steps):
    """The reader's fields are cells; a contour's output says they are on points (it
    carries them there), and a plane cut's keeps cells."""
    reader = _reader(steps)
    reader.UpdateInformation()
    assert od.field_associations(reader.GetOutputInformation(0)) == {"s": "cell", "t": "cell"}
    contour = od.TackOctreeContour(field="t", value=0.5)
    contour.SetInputConnection(reader.GetOutputPort())
    contour.UpdateInformation()
    assert od.field_associations(contour.GetOutputInformation(0)) == {"s": "point", "t": "point"}
    cut = od.TackOctreePlaneCut()
    cut.SetInputConnection(reader.GetOutputPort())
    cut.UpdateInformation()
    assert od.field_associations(cut.GetOutputInformation(0)) == {"s": "cell", "t": "cell"}


def test_a_request_in_one_branch_does_not_run_another(steps, reads, monkeypatch):
    """Two branches on one reader asking for different fields: the reader executes
    for each branch's request (views of one octree on the device, each field read
    once), and a filter runs again only when its own request changes, not when the
    reader executed for the other branch."""
    from tack.dataset import octree_contour, octree_cut

    runs = {"contour": 0, "cut": 0}
    contour_of, cut_of = octree_contour.contour, octree_cut.plane_cut

    def counted(name, function):
        def run(*args, **kwargs):
            runs[name] += 1
            return function(*args, **kwargs)
        return run

    monkeypatch.setattr(octree_contour, "contour", counted("contour", contour_of))
    monkeypatch.setattr(octree_cut, "plane_cut", counted("cut", cut_of))
    reader = _reader(steps)
    contour = od.TackOctreeContour(field="t", value=0.5)
    contour.SetInputConnection(reader.GetOutputPort())
    cut = od.TackOctreePlaneCut(origin=[0.5, 0.5, 0.5], normal=[0.0, 0.0, 1.0])
    cut.SetInputConnection(reader.GetOutputPort())

    def update(algorithm, names=()):
        algorithm.UpdateInformation()
        od.request_fields(algorithm.GetOutputInformation(0), names)
        algorithm.Update()
        return algorithm.GetOutputDataObject(0)

    surface = update(contour)
    assert runs == {"contour": 1, "cut": 0} and surface.GetNumberOfPoints() > 0
    sliced = update(cut, ["s"])                       # the reader executes for {s}
    assert runs == {"contour": 1, "cut": 1}
    assert sliced.GetCellData().HasArray("s") and not sliced.GetCellData().HasArray("t")
    for _ in range(2):                                 # each branch again, alternating
        update(contour)
        update(cut, ["s"])
    assert runs == {"contour": 1, "cut": 1}            # neither ran again
    update(cut, ["s", "t"])                            # the cut's own request changed
    assert runs == {"contour": 1, "cut": 2}
    assert reads == [(("t",), True), (("s",), False)]  # each field read once


def test_one_step_for_the_read_and_the_ranges(steps, reads):
    """The step a time shows is the last at or before it, for the read and for the
    ranges alike (one summary never describes two steps)."""
    reader = _reader(steps)
    reader.UpdateInformation()
    info = reader.GetOutputInformation(0)
    assert od.step_index([10.0, 20.0], 15.0) == 0 and od.step_index([10.0, 20.0], 5.0) == 0
    assert od.step_index([10.0, 20.0], 20.0) == 1
    assert od.available_fields(info, 19.9) == od.available_fields(info, 10.0)
    data = _update(reader, ["t"], time=19.9)
    assert data.GetInformation().Get(od.vtkDataObject.DATA_TIME_STEP()) == 10.0


def test_the_same_request_gets_the_same_view(steps, reads):
    """Branches alternating their requests get, each time, the same view of the step's
    octree for the same fields: a consumer that keeps work by its input (a volume's
    renderer) keeps it while the reader executes for the others."""
    reader = _reader(steps)
    first = _update(reader, ["s"]).dataset
    other = _update(reader, ["t"]).dataset
    again = _update(reader, ["s"]).dataset
    assert again is first and other is not first
    assert other.tree is first.tree                    # one structure on the device
    later = _update(reader, ["s"], time=20.0).dataset  # another step: another octree
    assert later is not first


def test_views_share_what_is_derived_from_the_structure(steps, reads):
    """Two consumers' views of the step's octree (different fields): what one derives
    from the structure (its geometry, its children table) is the other's too, made
    once, not once a view."""
    from tack.dataset.octree_topology import children

    reader = _reader(steps)
    first = _update(reader, ["s"]).dataset
    other = _update(reader, ["t"]).dataset
    assert first.fields.keys() == {"s"} and other.fields.keys() == {"t"}
    assert first.geometry()[0] is other.geometry()[0]
    assert children(first) is children(other)
    # A copy is the filter's own: what it sets on it (other marks) is not the views'.
    import copy

    mine = copy.copy(first)
    mine.marks = tack.zeros((mine.num_nodes,), tack.u8)
    assert other.marks is not mine.marks and first.marks is other.marks
    assert mine.fields.keys() == {"s"}


def test_the_lazy_readers_geometry_is_f32_and_cuts_alike(steps, reads):
    """The lazy reader's octrees make their geometry in f32 (half f64's memory); a
    plane cut of one has the cells of the same cut in f64."""
    from tack.dataset.octree_cut import plane_cut

    octree = _update(_reader(steps), ["s"], time=10.0).dataset
    corner, sides = octree.geometry()
    assert corner.dtype == tack.vec3(tack.f32) and octree.geometry_dtype == tack.f32
    whole = octree_io.read_octree(sorted(steps.glob("*.bp"))[0], fields=["s"])
    assert whole.geometry_dtype is None
    cut, reference = (plane_cut(o, [0.2, 0.1, 0.3], [0.3, 0.2, 0.9]) for o in (octree, whole))
    assert cut.num_cells == reference.num_cells > 0
