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
        self._dataset = dataset
        self._cache = {}

    @property
    def dataset(self):
        return self._dataset

    @dataset.setter
    def dataset(self, data):
        self._dataset = data
        self._cache = {}

    def cached(self, key, compute):
        """``compute()``, once per dataset: what VTK asks of the data every frame (its
        summary, a range) is computed once and shared by the object's copies, since
        a Tack dataset does not change once made."""
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def OnShallowCopy(self, source):
        self._dataset = getattr(source, "dataset", None)
        self._cache = getattr(source, "_cache", {}) if self._dataset is not None else {}

    def OnDeepCopy(self, source):
        self.OnShallowCopy(source)

    def OnInitialize(self):
        self.dataset = None

    def OnPrintSelf(self, indent):
        return f"{indent}DataSet: {self.dataset!r}\n"
