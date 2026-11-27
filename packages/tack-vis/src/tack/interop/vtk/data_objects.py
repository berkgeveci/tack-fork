# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack datasets as VTK data objects (study, ``study/octree-filters``).

``vtkTackDataSet`` is the base of the Python data objects that carry a Tack dataset
through a VTK pipeline as it is: a ``vtkPythonDataObject`` (a
``vtkExternalDataObject`` on a VTK that has it) holding ``dataset``. Copies share the
dataset, since Tack's filters never change their inputs in place. A subclass per
kind of Tack dataset says what VTK may see of it (``OnDescribe``, ``OnComputeRange``,
``OnConvertTo``): ``octree_data.vtkTackOctreeDataSet`` for ``OctreeDataSet``.
"""

try:
    from vtkmodules.vtkFiltersPython import vtkPythonDataObject
except ImportError:                       # a VTK without FiltersPython (the wheels)
    vtkPythonDataObject = None

__all__ = ["vtkTackDataSet"]


class vtkTackDataSet(vtkPythonDataObject if vtkPythonDataObject is not None else object):
    """A Tack dataset in a VTK pipeline (``dataset``, None when empty)."""

    #: The summary's kind (``vtkDataObjectSummary.GetKind``).
    kind = "tack"

    def __init__(self, dataset=None):
        self.dataset = dataset

    def OnShallowCopy(self, source):
        self.dataset = getattr(source, "dataset", None)

    def OnDeepCopy(self, source):
        self.dataset = getattr(source, "dataset", None)

    def OnInitialize(self):
        self.dataset = None

    def OnPrintSelf(self, indent):
        return f"{indent}DataSet: {self.dataset!r}\n"
