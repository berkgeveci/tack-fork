# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Fides' tack layout in situ: the reader ParaView's Catalyst uses for a
``fides_conduit`` channel whose schema describes a data set by its geometry,
cells and fields (Fides' ``docs/dev/tack-layout.md``).

A simulation's Catalyst adaptor writes an ordinary ``fides_conduit`` channel
(``catalyst/channels/<name>/``): its ``data`` (variables and the attributes the
schema points to), its ``schema`` (Fides' JSON, as a string) or ``schema_file``,
and, optionally, ``paths/<source>`` for the schema's file data sources. ParaView
reads the models VTK knows with Fides' own reader; for a model a Python package
registers a reader for, under the entry-point group
``paraview.catalyst.fides_readers``, it makes that reader the channel's producer.
ParaView names a schema of the tack layout ``tack_layout``, whatever its
top-level key. Tack registers this reader for ``tack_layout`` and for the
``finite_element`` prototype (``pyproject.toml``), so installing Tack is what
makes them readable; neither ParaView nor the simulation names Tack.

``FidesChannelReader`` is a VTK Python algorithm: no input, one output, a
``vtkTackMeshData`` (``tack.interop.vtk.mesh_data``), the Tack dataset with
every order and basis kept. Each update it reads its channel from the node the
simulation passed to ``catalyst_execute``
(``vtkInSituPythonConduitHelper.GetCatalystParameters()``), gives Fides views of
its arrays (nothing is copied on the way), and reads Fides' IR into Tack
(``tack.interop.fides``). The arrays are the simulation's memory, so the dataset
is valid for the step it was read in, as any Catalyst producer's is. One Fides
reader serves every step, so static parts (a bases file) are read once."""

import json

from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonDataModel import vtkDataObject

__all__ = ["FidesChannelReader"]


def _mirror(src, dst):
    """``src`` (a Conduit node of Catalyst's, ``catalyst_conduit``) as ``dst`` (a
    ``conduit.Node``, the type Fides takes): the same tree, strings and numbers
    copied, arrays set external (views)."""
    kind = src.dtype()
    if kind.is_list():
        for i in range(src.number_of_children()):
            _mirror(src.child(i), dst.append())
    elif kind.is_object():
        for i, name in enumerate(src.child_names()):
            _mirror(src.child(i), dst.fetch(name))
    elif kind.is_string():
        dst.set(src.value())
    elif not kind.is_empty():
        value = src.value()
        if hasattr(value, "ctypes") and getattr(value, "ndim", 0) > 0:
            dst.set_external(value)
        else:
            dst.set(value)


def _conduit_source(schema):
    """The name of the schema's one Conduit data source: the channel's data."""
    model = next(iter(json.loads(schema).values()))
    names = [s["name"] for s in model.get("data_sources", []) if s.get("type") == "conduit"]
    if len(names) != 1:
        raise RuntimeError(f"a fides_conduit schema has one Conduit data source (the channel's "
                           f"data), not {len(names)}")
    return names[0]


class FidesChannelReader(VTKPythonAlgorithmBase):
    """A Catalyst ``fides_conduit`` channel's tack-layout data, through Fides, as a
    ``vtkTackMeshData``."""

    def __init__(self):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=0, nOutputPorts=1,
                                        outputType="vtkDataObject")
        self._channel = ""
        self._reader = None
        self._schema = None
        self._source = None
        self._held = None                  # this step's Conduit node, which Fides reads

    def SetChannelName(self, name):
        if name != self._channel:
            self._channel = name
            self.Modified()

    def RequestInformation(self, request, inInfo, outInfo):
        # In situ every rank reads its own channel: each piece is that rank's data. A
        # source that does not say it handles pieces runs on piece 0 alone, and the
        # other ranks get an empty output.
        from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm

        outInfo.GetInformationObject(0).Set(vtkAlgorithm.CAN_HANDLE_PIECE_REQUEST(), 1)
        return 1

    def RequestDataObject(self, request, inInfo, outInfo):
        from tack.interop.vtk.mesh_data import vtkTackMeshData

        info = outInfo.GetInformationObject(0)
        if not isinstance(info.Get(vtkDataObject.DATA_OBJECT()), vtkTackMeshData):
            info.Set(vtkDataObject.DATA_OBJECT(), vtkTackMeshData())
        return 1

    def _fides(self, channel):
        """The Fides reader for this channel's schema, made once (and again only when
        the schema changes)."""
        import fides

        if channel.has_path("schema"):
            schema = channel.fetch_existing("schema").value()
        else:
            with open(channel.fetch_existing("schema_file").value()) as f:
                schema = f.read()
        if self._reader is None or schema != self._schema:
            self._reader = fides.Reader(schema, fides.InputType.JSONString)
            self._schema, self._source = schema, _conduit_source(schema)
            if channel.has_path("paths"):
                paths = channel.fetch_existing("paths")
                for i, name in enumerate(paths.child_names()):
                    self._reader.set_data_source_path(name, paths.child(i).value())
        return self._reader

    def RequestData(self, request, inInfo, outInfo):
        import conduit
        from paraview.modules.vtkPVInSitu import vtkInSituPythonConduitHelper

        from tack.interop.fides import to_dataset
        from tack.interop.vtk.mesh_data import vtkTackMeshData

        params = vtkInSituPythonConduitHelper.GetCatalystParameters()
        path = f"catalyst/channels/{self._channel}"
        if params is None or not params.has_path(path):
            raise RuntimeError(f"no Catalyst channel {self._channel!r} in this step's node")
        channel = params.fetch_existing(path)
        reader = self._fides(channel)
        node = conduit.Node()
        _mirror(channel.fetch_existing("data"), node)
        reader.set_data_source_node(self._source, node)
        self._held = node
        pieces = to_dataset(reader.read())
        if isinstance(pieces, dict):
            raise RuntimeError(f"channel {self._channel!r} holds {len(pieces)} datasets; "
                               "this reader gives one")
        dataset = pieces[0] if len(pieces) == 1 else pieces
        if channel.has_path("state/time"):
            dataset.time = float(channel.fetch_existing("state/time").value())
        output = outInfo.GetInformationObject(0).Get(vtkDataObject.DATA_OBJECT())
        if not isinstance(output, vtkTackMeshData):
            raise RuntimeError(f"the output is a {type(output).__name__}, not a vtkTackMeshData")
        output.dataset = dataset
        return 1
