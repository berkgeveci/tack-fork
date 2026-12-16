# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``TackFidesReader``: Fides data in a VTK pipeline, read by ``tack.interop.fides``.

A Fides data model (a JSON file or string, or a BP file that keeps its own) is read
through Fides' Python bindings into Tack datasets, then given to the pipeline as
what it is. Regular data (coordinates, cells and fields as VTK knows them) is
VTK's own: a ``vtkPartitionedDataSet``, converted by ``dataset_to_vtk`` sharing
the arrays. Finite-element data is Tack's: a ``vtkTackMeshData`` (VTK master's
``vtkPythonDataObject``), which Tack's VTK algorithms take whole and
``FromMeshData`` turns into VTK cells. A data model of several datasets
(``datasets[]``) gives a ``vtkPartitionedDataSetCollection`` of them, each named,
each of its own kind. VTK's own ``vtkFidesReader`` (C++) reads regular data
without Python or Tack.

    reader = TackFidesReader()
    reader.SetFileName("model.json")
    reader.SetDataSourcePath("mesh", "run.bp")
    reader.Update()

A stream (ADIOS2's SST engine, or a BP file still being written) is read a step at
a time, in order, as ``vtkFidesReader`` reads one:

    reader.SetStreamSteps(True)
    reader.UpdateInformation()                 # begins the first step
    while True:
        reader.PrepareNextStep()               # the first call stays on it
        if reader.GetNextStepStatus() != TackFidesReader.OK:
            break                              # NotReady: try again; EndOfStream: done
        reader.Update()

The design is ``docs/design/plans/fides-reader.md`` (stage 2)."""

import json
import os
import weakref

from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import vtkDataArraySelection
from vtkmodules.vtkCommonDataModel import (
    vtkDataObject,
    vtkPartitionedDataSet,
    vtkPartitionedDataSetCollection,
)
from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

__all__ = ["TackFidesReader", "is_finite_element"]


def _model(data_model):
    """The data model as a ``dict`` (a JSON file or string), or ``None`` for a BP
    file's own."""
    text = os.fspath(data_model)
    if not text.lstrip().startswith("{"):
        if text.rstrip("/").endswith(".bp") or os.path.isdir(text):
            return None
        with open(text) as f:
            text = f.read()
    try:
        model = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"the data model is not JSON: {error}") from None
    return model if isinstance(model, dict) else None


def _tack_layout(body):
    """Whether a schema body is the tack layout's: it has a geometry and cells."""
    return isinstance(body, dict) and "geometry" in body and "cells" in body


def _finite_element_parts(data_model):
    """``(whole, names)``: whether the data model is one finite-element dataset (the
    tack layout, or the ``finite_element`` prototype), and the names of its
    ``datasets[]`` entries that are, as Fides reads them."""
    model = _model(data_model)
    if not model:
        return False, set()
    name, body = next(iter(model.items()))
    if name == "finite_element" or _tack_layout(body):
        return True, set()
    datasets = body.get("datasets", []) if isinstance(body, dict) else []
    return False, {d.get("name") for d in datasets
                   if isinstance(d, dict) and ("finite_element" in d or _tack_layout(d)
                                               or _tack_layout(d.get("data_set")))}


def is_finite_element(data_model):
    """Whether a Fides data model has finite-element data, as Fides reads it: a body
    of the tack layout (a ``geometry`` and ``cells``), the prototype's top-level key
    ``finite_element``, or a ``datasets[]`` entry with either.

    Parameters
    ----------
    data_model : str or os.PathLike
        A JSON file, a JSON string, or a BP file (whose own data models, as Fides'
        writer makes them, are never finite-element ones).

    Returns
    -------
    bool
        Whether it has.

    Raises
    ------
    ValueError
        If a JSON data model does not parse.
    """
    whole, names = _finite_element_parts(data_model)
    return whole or bool(names)


class TackFidesReader(VTKPythonAlgorithmBase):
    """Reads a Fides data model into a VTK pipeline through Tack.

    The output is VTK's data for regular data (a ``vtkPartitionedDataSet``) and a
    ``vtkTackMeshData`` for finite-element data; a data model of several datasets
    (``datasets[]``) gives a ``vtkPartitionedDataSetCollection``, each dataset a
    partitioned dataset of its own kind (VTK's datasets, or one
    ``vtkTackMeshData``), named. Steps are VTK's time steps, or with
    ``StreamSteps`` a stream's, one at a time (``PrepareNextStep``); a piece request
    reads that piece's share of Fides' blocks; the point and cell array selections
    (one selection of every field) choose the fields.

    Parameters
    ----------
    device : str or tack.Device, optional
        Where finite-element data goes after reading (Fides reads to the host).

    Notes
    -----
    Whole-dataset fields (VTK's field data) are left out with a warning until
    Tack's datasets have a place for them (issue #677).
    """

    #: ``GetNextStepStatus``'s values, as ``vtkFidesReader``'s ``StepStatus``.
    OK, NotReady, EndOfStream = 0, 1, 2

    def __init__(self, device=None):
        # The output's type is the data model's (RequestDataObject): the port names
        # their common base, which the executive's check of the output passes.
        super().__init__(nInputPorts=0, nOutputPorts=1, outputType="vtkDataObject")
        self._data_model = None
        self._sources = {}
        self._device = device
        self._reader = None
        self._stream = False
        self._status = self.NotReady
        self._prepared = False            # a stream's first step begun, not yet prepared
        self._started = False             # a stream's first step begun at all
        self._selection = vtkDataArraySelection()
        owner = weakref.ref(self)

        def modified(*_):
            if (reader := owner()) is not None:
                reader.Modified()

        self._selection.AddObserver("ModifiedEvent", modified)

    # ── Parameters ──────────────────────────────────────────────────

    def SetFileName(self, path):
        """Sets the data model: a JSON file, or a BP file that keeps its own."""
        self._set_model(None if path is None else os.path.expanduser(os.fspath(path)))

    def GetFileName(self):
        model = self._data_model
        return None if model is None or model.lstrip().startswith("{") else model

    file_name = property(GetFileName, SetFileName)

    def SetDataModel(self, text):
        """Sets the data model as a JSON string."""
        self._set_model(text)

    def GetDataModel(self):
        return self._data_model

    def _set_model(self, model):
        if model != self._data_model:
            self._data_model = model
            self._close()
            self.Modified()

    def SetDataSourcePath(self, name, path):
        """Sets data source ``name`` of the data model to a file or stream."""
        self._set_source(name, os.path.expanduser(os.fspath(path)))

    def SetDataSourceNode(self, name, node):
        """Sets data source ``name`` of the data model to an in-memory ``conduit.Node``,
        which the reader keeps (and reads again on each update)."""
        self._set_source(name, node)

    def GetDataSources(self):
        """Gives the data sources set, by name."""
        return dict(self._sources)

    def ClearDataSources(self):
        """Forgets every data source set."""
        if self._sources:
            self._sources = {}
            self._close()
            self.Modified()

    def _set_source(self, name, source):
        if self._sources.get(name) is not source:
            self._sources[name] = source
            self._close()
            self.Modified()

    def GetPointDataArraySelection(self):
        """Gives the selection of fields to read (every field, points' and cells')."""
        return self._selection

    def GetCellDataArraySelection(self):
        """Gives the selection of fields to read (every field, points' and cells')."""
        return self._selection

    def SetStreamSteps(self, stream):
        """Sets whether to read the sources as streams: a step at a time, in order
        (``PrepareNextStep``), with no time steps to choose from (default false)."""
        stream = bool(stream)
        if stream != self._stream:
            self._stream = stream
            self._close()
            self.Modified()

    def GetStreamSteps(self):
        return self._stream

    def StreamStepsOn(self):
        self.SetStreamSteps(True)

    def StreamStepsOff(self):
        self.SetStreamSteps(False)

    stream_steps = property(GetStreamSteps, SetStreamSteps)

    # ── Streams ─────────────────────────────────────────────────────

    def PrepareNextStep(self):
        """Moves a stream to its next step, which the next update reads; the first
        call after ``UpdateInformation`` stays on the step it began. Sets
        ``GetNextStepStatus``, without waiting for a step the writer has not
        finished (``NotReady``: call again)."""
        if not self._stream:
            raise ValueError("PrepareNextStep() moves a stream: SetStreamSteps(True) first")
        if self._prepared:
            self._prepared = False                     # UpdateInformation began it
            self._status = self.OK
        else:
            if not self._started:
                self.UpdateInformation()                # begins the first step
                self.PrepareNextStep()
                return
            moved = self._opened().advance(wait=False)
            self._status = (self.NotReady if moved is None
                            else self.OK if moved else self.EndOfStream)
        self.Modified()

    def GetNextStepStatus(self):
        """Gives what the last ``PrepareNextStep`` found: ``OK``, ``NotReady`` or
        ``EndOfStream``."""
        return self._status

    def GetTimeOfCurrentStep(self):
        """Gives a stream's current step's time (``None`` where it has none)."""
        if not self._stream:
            raise ValueError("GetTimeOfCurrentStep() is a stream's: a file's steps are VTK's "
                             "time steps")
        return self._opened().time

    # ── Reading ─────────────────────────────────────────────────────

    def _close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._status, self._prepared, self._started = self.NotReady, False, False

    def _opened(self):
        """The ``tack.interop.fides.Reader`` of the current data model and sources."""
        if self._reader is None:
            if self._data_model is None:
                raise ValueError("TackFidesReader needs a data model (SetFileName or "
                                 "SetDataModel)")
            from tack.interop import fides
            from tack.interop.vtk import world

            self._reader = fides.Reader(self._data_model, self._sources or None,
                                        world=world(), streaming=self._stream)
        return self._reader

    def _list_fields(self):
        """Adds the data's fields to the selection, each read unless deselected."""
        known = {self._selection.GetArrayName(i)
                 for i in range(self._selection.GetNumberOfArrays())}
        for name in dict.fromkeys(name for name, _ in self._reader.fields):
            if name not in known:
                self._selection.AddArray(name, True)

    def _output_class(self):
        whole, names = _finite_element_parts(self._data_model)
        if self._opened().dataset_names:
            return vtkPartitionedDataSetCollection
        if whole:
            from tack.interop.vtk.mesh_data import vtkTackMeshData

            return vtkTackMeshData
        return vtkPartitionedDataSet

    def RequestDataObject(self, request, inInfo, outInfo):
        if is_finite_element(self._data_model):
            from tack.interop.vtk.mesh_data import available

            if not available():
                raise RuntimeError("finite-element data gives a vtkTackMeshData, which needs a "
                                   "VTK with vtkPythonDataObject (VTK master)")
        kind = self._output_class()
        info = outInfo.GetInformationObject(0)
        if type(info.Get(vtkDataObject.DATA_OBJECT())) is not kind:
            info.Set(vtkDataObject.DATA_OBJECT(), kind())
        return 1

    def RequestInformation(self, request, inInfo, outInfo):
        reader = self._opened()
        if self._stream and not self._started:
            # A stream's variables are known only once a step has begun (BP5's and
            # SST's): begin the first, which the first PrepareNextStep stays on.
            moved = reader.advance(wait=True)
            self._started = True
            self._prepared = bool(moved)
            if not moved:
                self._status = self.EndOfStream
        info = outInfo.GetInformationObject(0)
        info.Remove(SDDP.TIME_STEPS())
        info.Remove(SDDP.TIME_RANGE())
        info.Set(vtkAlgorithm.CAN_HANDLE_PIECE_REQUEST(), 1)
        if self._status != self.EndOfStream:
            self._list_fields()
        times = reader.times
        if times:
            info.Set(SDDP.TIME_STEPS(), times, len(times))
            info.Set(SDDP.TIME_RANGE(), (times[0], times[-1]), 2)
        return 1

    def _step(self, info):
        """The step VTK's update time asks for: the one nearest it (a stream's: its
        current one, ``None``)."""
        times = self._reader.times
        if self._stream or not times or not info.Has(SDDP.UPDATE_TIME_STEP()):
            return None
        wanted = info.Get(SDDP.UPDATE_TIME_STEP())
        return min(range(len(times)), key=lambda s: abs(times[s] - wanted))

    def _blocks(self, info):
        """This piece's share of the blocks: contiguous, the first pieces one more."""
        if not info.Has(SDDP.UPDATE_NUMBER_OF_PIECES()):
            return None
        pieces = info.Get(SDDP.UPDATE_NUMBER_OF_PIECES())
        piece = info.Get(SDDP.UPDATE_PIECE_NUMBER())
        if pieces <= 1:
            return None
        n = self._reader.number_of_blocks
        share, extra = divmod(n, pieces)
        first = piece * share + min(piece, extra)
        return list(range(first, first + share + (piece < extra)))

    def RequestData(self, request, inInfo, outInfo):
        reader = self._opened()
        if self._stream and self._status == self.EndOfStream:
            raise ValueError("the stream has ended: there is no step to read")
        info = outInfo.GetInformationObject(0)
        step = self._step(info)
        fields = [self._selection.GetArrayName(i)
                  for i in range(self._selection.GetNumberOfArrays())
                  if self._selection.GetArraySetting(i)]
        data = reader.read(step, fields=fields, blocks=self._blocks(info))
        output = self.GetOutputData(outInfo, 0)
        whole, names = _finite_element_parts(self._data_model)
        if isinstance(data, dict):
            output.ShallowCopy(self._collection(data, names))
        elif whole:
            output.dataset = data
            if self._device is not None:
                output.on(self._device)
        else:
            from tack.interop.vtk import dataset_to_vtk

            output.ShallowCopy(dataset_to_vtk(data, copy=False))
        time = reader.time if self._stream else (reader.times[step or 0] if reader.times
                                                 else None)
        if time is not None:
            output.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), time)
        if self._stream:
            self._status = self.NotReady               # read: the next needs preparing
        return 1

    def _collection(self, data, finite_element):
        """A data model's datasets (``{name: PartitionedDataSet}``) as a named collection:
        each a partitioned dataset of VTK's datasets, or of one ``vtkTackMeshData`` for
        a finite-element one."""
        from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet

        from tack.interop.vtk import dataset_to_vtk

        out = vtkPartitionedDataSetCollection()
        out.SetNumberOfPartitionedDataSets(len(data))
        for i, (name, pieces) in enumerate(data.items()):
            if name in finite_element:
                from tack.interop.vtk.mesh_data import vtkTackMeshData

                mesh = vtkTackMeshData(pieces)
                if self._device is not None:
                    mesh.on(self._device)
                part = vtkPartitionedDataSet()
                part.SetNumberOfPartitions(1)
                part.SetPartition(0, mesh)
            else:
                part = dataset_to_vtk(pieces, copy=False)
            out.SetPartitionedDataSet(i, part)
            out.GetMetaData(i).Set(vtkCompositeDataSet.NAME(), name)
        return out
