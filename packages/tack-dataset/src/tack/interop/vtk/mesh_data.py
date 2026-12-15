# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``vtkTackMeshData``: a Tack mesh dataset as a data object of its own in a VTK
pipeline: unstructured, shaped, mixed and polyhedral meshes, with finite-volume or
finite-element fields of any order.

Tack's data model says more than VTK's datasets can hold: spaces of any order and
basis, discontinuous (``L2``) fields, DOF tables, fields on faces and edges. Between
Tack's VTK algorithms such a dataset goes as a ``vtkTackMeshData``, which holds the
Tack dataset itself (a ``DataSet`` or a ``PartitionedDataSet``), so nothing is
converted between filters and nothing is lost. VTK's own filters do not take one:
``FromMeshData`` (``tack.interop.vtk.algorithms``) turns it into VTK cells, Lagrange
cells for higher orders, and ``ToMeshData`` turns a VTK dataset into one.

It is a ``vtkPythonDataObject`` (VTK's ``FiltersPython``, newer than VTK 9.7.1): a
data object defined in Python, whose copies (the ``NewInstance`` and
``ShallowCopy`` VTK's executives and ParaView's post filter make) share the Tack
dataset, and which a filter names as its input type by class name
(``INPUT_REQUIRED_DATA_TYPE = "vtkTackMeshData"``).

    data = vtkTackMeshData(dataset)
    data.dataset                   # the Tack dataset
    data.on(device)                # it on a device, moved once and kept
"""

__all__ = ["available", "vtkTackMeshData"]

try:
    from vtkmodules.vtkFiltersPython import vtkPythonDataObject
except ImportError:                     # a VTK without it: 9.7.1 and older
    vtkPythonDataObject = None


def available():
    """Whether this VTK has ``vtkPythonDataObject``, which ``vtkTackMeshData`` needs."""
    return vtkPythonDataObject is not None


def _nbytes(data):
    """The bytes a Tack dataset's stored arrays take: its topology's, geometry's and
    fields'; an implicit array counts nothing."""
    from tack.dataset import PartitionedDataSet

    if isinstance(data, PartitionedDataSet):
        return sum(_nbytes(piece) for piece in data)
    arrays = [getattr(data.topology, name, None) for name in data.topology._STORED]
    arrays += [field.values for field in (data.geometry, *data.fields.values())]
    total = 0
    for array in arrays:
        try:
            total += int(array.nbytes)
        except (AttributeError, TypeError):
            pass                         # implicit arrays: no storage of their own
    return total


if vtkPythonDataObject is not None:

    class vtkTackMeshData(vtkPythonDataObject):
        """A Tack ``DataSet`` or ``PartitionedDataSet`` in a VTK pipeline.

        ``dataset`` is the Tack dataset (``None`` when empty); setting it marks the
        object modified and stamps VTK's ``DATA_TIME_STEP`` with the dataset's time.
        Shallow copies share it, and the copies ``on(device)`` made; a deep copy
        shares it too, since Tack's filters never write into their inputs (a
        dataset is a value to them).
        """

        def __init__(self, dataset=None):
            self._dataset = None
            self._copies = {}
            if dataset is not None:
                self.dataset = dataset

        @property
        def dataset(self):
            return self._dataset

        @dataset.setter
        def dataset(self, data):
            from vtkmodules.vtkCommonDataModel import vtkDataObject

            from tack.dataset import DataSet, PartitionedDataSet

            if data is not None and not isinstance(data, (DataSet, PartitionedDataSet)):
                raise TypeError(f"a vtkTackMeshData holds a DataSet or a PartitionedDataSet, "
                                f"not a {type(data).__name__}")
            self._dataset = data
            self._copies = {}
            info = self.GetInformation()
            time = _time_of(data)
            if time is None:
                info.Remove(vtkDataObject.DATA_TIME_STEP())
            else:
                info.Set(vtkDataObject.DATA_TIME_STEP(), time)
            self.Modified()

        def on(self, device):
            """The dataset on ``device`` (a ``tack.Device``, or ``None`` for where it
            is): itself where it is there, else a copy, made once and shared by this
            object's shallow copies."""
            data = self._dataset
            if data is None or device is None:
                return data
            moved = self._copies.get(device)
            if moved is None:
                moved = self._copies[device] = _to_device(data, device)
            return moved

        # ── vtkPythonDataObject's hooks ─────────────────────────────

        def OnShallowCopy(self, source):
            if isinstance(source, vtkTackMeshData):
                self._dataset, self._copies = source._dataset, source._copies
            else:
                self._dataset, self._copies = None, {}

        def OnDeepCopy(self, source):
            self.OnShallowCopy(source)

        def OnInitialize(self):
            self._dataset, self._copies = None, {}

        def OnGetActualMemorySize(self):
            return 0 if self._dataset is None else (_nbytes(self._dataset) + 1023) // 1024

        def OnPrintSelf(self, indent):
            """The dataset's description (what ``print`` shows of it), under VTK's own
            lines: ``print(fe)`` and ``fe.Print()``."""
            from tack.dataset._describe import body

            data = self._dataset
            if data is None:
                return f"{indent}Dataset: none\n"
            lines = [f"{indent}Dataset: {type(data).__name__}", *body(data, indent + "  ")]
            if self._copies:
                lines.append(f"{indent}Copies On: {', '.join(map(str, self._copies))}")
            return "\n".join(lines) + "\n"

        def __repr__(self):
            return f"<vtkTackMeshData {self._dataset!r}>"

else:
    vtkTackMeshData = None


def _to_device(data, device):
    """``data`` on ``device``; pieces each moved, in the same world."""
    from tack.dataset import PartitionedDataSet

    if isinstance(data, PartitionedDataSet):
        return PartitionedDataSet([piece.to_device(device) for piece in data], world=data.world)
    return data.to_device(device)


def _time_of(data):
    """A dataset's time, or a partitioned one's first piece's."""
    from tack.dataset import PartitionedDataSet

    if data is None:
        return None
    if isinstance(data, PartitionedDataSet):
        return next((piece.time for piece in data), None)
    return data.time
