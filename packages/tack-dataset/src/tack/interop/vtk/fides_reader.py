# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``TackFidesReader``: Fides data in a VTK pipeline, read by ``tack.interop.fides``.

A Fides data model (a JSON file or string, or a BP file that keeps its own) is read
through Fides' Python bindings into Tack datasets, then given to the pipeline as
what it is. A regular model (coordinates, cells and fields as VTK knows them) gives
VTK's own data: a ``vtkPartitionedDataSet``, or a ``vtkPartitionedDataSetCollection``
of a data model's datasets, converted by ``dataset_to_vtk`` sharing the arrays. A
finite-element model gives Tack's: a ``vtkTackMeshData`` (VTK master's
``vtkPythonDataObject``), which Tack's VTK algorithms take whole and
``FromMeshData`` turns into VTK cells. VTK's own ``vtkFidesReader`` (C++) reads
regular models without Python or Tack.

    reader = TackFidesReader()
    reader.SetFileName("model.json")
    reader.SetDataSourcePath("mesh", "run.bp")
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


def is_finite_element(data_model):
    """Whether a Fides data model is a finite-element one, as Fides reads it: the
    top-level key ``finite_element``, or a ``datasets[]`` entry with a
    ``finite_element`` body.

    Parameters
    ----------
    data_model : str or os.PathLike
        A JSON file, a JSON string, or a BP file (whose own data models, as Fides'
        writer makes them, are never finite-element ones).

    Returns
    -------
    bool
        Whether it is.

    Raises
    ------
    ValueError
        If a JSON data model does not parse.
    """
    text = os.fspath(data_model)
    if not text.lstrip().startswith("{"):
        if text.rstrip("/").endswith(".bp") or os.path.isdir(text):
            return False
        with open(text) as f:
            text = f.read()
    try:
        model = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"the data model is not JSON: {error}") from None
    if not isinstance(model, dict) or not model:
        return False
    name, body = next(iter(model.items()))
    if name == "finite_element":
        return True
    datasets = body.get("datasets", []) if isinstance(body, dict) else []
    return any(isinstance(d, dict) and "finite_element" in d for d in datasets)


class TackFidesReader(VTKPythonAlgorithmBase):
    """Reads a Fides data model into a VTK pipeline through Tack.

    The output is VTK's data for a regular data model (a ``vtkPartitionedDataSet``,
    or a ``vtkPartitionedDataSetCollection`` for one with ``datasets[]``), and a
    ``vtkTackMeshData`` for a finite-element one. Steps are VTK's time steps; a
    piece request reads that piece's share of Fides' blocks; the point and cell
    array selections (one selection of every field) choose the fields.

    Parameters
    ----------
    device : str or tack.Device, optional
        Where a ``vtkTackMeshData`` output's dataset goes after reading (Fides
        reads to the host).

    Notes
    -----
    Whole-dataset fields (VTK's field data) are left out with a warning until
    Tack's datasets have a place for them (issue #677). A data model of several
    finite-element datasets is refused: a ``vtkTackMeshData`` holds one.
    """

    def __init__(self, device=None):
        # The output's type is the data model's (RequestDataObject): the port names
        # their common base, which the executive's check of the output passes.
        super().__init__(nInputPorts=0, nOutputPorts=1, outputType="vtkDataObject")
        self._data_model = None
        self._sources = {}
        self._device = device
        self._reader = None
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

    # ── Reading ─────────────────────────────────────────────────────

    def _close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def _opened(self):
        """The ``tack.interop.fides.Reader`` of the current data model and sources."""
        if self._reader is None:
            if self._data_model is None:
                raise ValueError("TackFidesReader needs a data model (SetFileName or "
                                 "SetDataModel)")
            from tack.interop import fides
            from tack.interop.vtk import world

            self._reader = fides.Reader(self._data_model, self._sources or None, world=world())
            known = {self._selection.GetArrayName(i)
                     for i in range(self._selection.GetNumberOfArrays())}
            for name in dict.fromkeys(name for name, _ in self._reader.fields):
                if name not in known:
                    self._selection.AddArray(name, True)
        return self._reader

    def _finite_element(self):
        return is_finite_element(self._data_model)

    def RequestDataObject(self, request, inInfo, outInfo):
        if self._finite_element():
            from tack.interop.vtk.mesh_data import available, vtkTackMeshData

            if not available():
                raise RuntimeError("a finite-element data model gives a vtkTackMeshData, "
                                   "which needs a VTK with vtkPythonDataObject (VTK master)")
            kind = vtkTackMeshData
        elif self._opened().dataset_names:
            kind = vtkPartitionedDataSetCollection
        else:
            kind = vtkPartitionedDataSet
        info = outInfo.GetInformationObject(0)
        if type(info.Get(vtkDataObject.DATA_OBJECT())) is not kind:
            info.Set(vtkDataObject.DATA_OBJECT(), kind())
        return 1

    def RequestInformation(self, request, inInfo, outInfo):
        reader = self._opened()
        info = outInfo.GetInformationObject(0)
        info.Remove(SDDP.TIME_STEPS())
        info.Remove(SDDP.TIME_RANGE())
        info.Set(vtkAlgorithm.CAN_HANDLE_PIECE_REQUEST(), 1)
        times = reader.times
        if times:
            info.Set(SDDP.TIME_STEPS(), times, len(times))
            info.Set(SDDP.TIME_RANGE(), (times[0], times[-1]), 2)
        return 1

    def _step(self, info):
        """The step VTK's update time asks for: the one nearest it."""
        times = self._reader.times
        if not times or not info.Has(SDDP.UPDATE_TIME_STEP()):
            return 0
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
        info = outInfo.GetInformationObject(0)
        step = self._step(info)
        fields = [self._selection.GetArrayName(i)
                  for i in range(self._selection.GetNumberOfArrays())
                  if self._selection.GetArraySetting(i)]
        blocks = self._blocks(info)
        data = reader.read(step, fields=fields, blocks=blocks)
        output = self.GetOutputData(outInfo, 0)
        if self._finite_element():
            if isinstance(data, dict):
                raise NotImplementedError("a data model of several finite-element datasets: "
                                          "a vtkTackMeshData holds one")
            output.dataset = data
            if self._device is not None:
                output.on(self._device)
        else:
            from tack.interop.vtk import dataset_to_vtk

            output.ShallowCopy(dataset_to_vtk(data, copy=False))
            if isinstance(data, dict):
                self._name_datasets(output, list(data))
        times = reader.times
        if times:
            output.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), times[step])
        return 1

    @staticmethod
    def _name_datasets(output, names):
        """Names each partitioned dataset of a collection, as its Fides dataset."""
        from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet

        for i, name in enumerate(names[:output.GetNumberOfPartitionedDataSets()]):
            output.GetMetaData(i).Set(vtkCompositeDataSet.NAME(), name)
