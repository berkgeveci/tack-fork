# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack data in VTK pipelines as ``vtkExternalDataObject``s (prototype).

VTK sees only what its machinery needs (the vault's Python data objects proposal,
"The C++ layer's minimal API"): the object's life (``vtkPythonDataObject``), a
summary (``OnDescribe``), a range when asked (``OnComputeRange``) and a conversion
to VTK data (``OnConvertTo``, through ``vtkExternalDataToDataObject``). Everything
else is Tack's: the readers' output, the filters, the volume mapper read the Tack
dataset the object holds.

- ``vtkTackData``: the base, holding ``dataset``; ``vtkTackOctree`` an
  ``OctreeDataSet``, converted to a ``vtkHyperTreeGrid``.
- ``TackOctreeReader``: an octree ``.bp`` file as a ``vtkTackOctree`` (the stand-in
  for a reader at the edge, Fides).
- ``TackOctreeLimitDepth``: a Tack filter, octree in, octree out.
- ``TackOctreeVolumeMapper``: the AMR session's ``TackVolumeMapper`` reading its
  input from the pipeline.
"""

import numpy as np
from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import (
    VTK_DOUBLE,
    VTK_FLOAT,
    VTK_HYPER_TREE_GRID,
    VTK_INT,
    VTK_LONG_LONG,
    VTK_UNSIGNED_CHAR,
    VTK_UNSIGNED_INT,
    VTK_UNSIGNED_LONG_LONG,
)
from vtkmodules.vtkCommonDataModel import vtkDataObject
from vtkmodules.vtkFiltersPython import vtkPythonDataObject

import tack
from tack.dataset import octree_filters
from tack.dataset import octree_io as oio
from tack.dataset.octree import _root_cells

_VTK_TYPE = {"f32": VTK_FLOAT, "f64": VTK_DOUBLE, "i32": VTK_INT, "i64": VTK_LONG_LONG,
             "u8": VTK_UNSIGNED_CHAR, "u32": VTK_UNSIGNED_INT, "u64": VTK_UNSIGNED_LONG_LONG}
CELLS = vtkDataObject.FIELD_ASSOCIATION_CELLS


class vtkTackData(vtkPythonDataObject):
    """A Tack dataset in a VTK pipeline. Shallow and deep copies share it: a Tack
    dataset is not changed in place by the filters that pass it on."""

    kind = "tack"

    def __init__(self, dataset=None):
        self.dataset = dataset

    def SetDataSet(self, dataset):
        self.dataset = dataset
        self.Modified()

    def OnShallowCopy(self, source):
        self.dataset = getattr(source, "dataset", None)

    def OnDeepCopy(self, source):
        self.dataset = getattr(source, "dataset", None)

    def OnInitialize(self):
        self.dataset = None

    def OnPrintSelf(self, indent):
        return f"{indent}DataSet: {self.dataset!r}\n"


class vtkTackOctree(vtkTackData):
    """An ``OctreeDataSet``. Its cells, for VTK, are its leaves; its arrays its
    fields, cell data."""

    kind = "tack.octree"

    def OnGetActualMemorySize(self):
        o = self.dataset
        if o is None:
            return 0
        held = [o.tree, o.level, o.key, o.marks, *o.fields.values()]
        return sum(a.nbytes for a in held) // 1024

    def OnDescribe(self, summary):
        o = self.dataset
        if o is None:
            return False
        summary.SetKind(self.kind)
        lo, size = _root_cells(o.roots)
        held = np.unique(o._tree)
        if len(held):
            low = lo[held].min(axis=0) + np.asarray(o.origin)
            high = (lo[held] + size[held]).max(axis=0) + np.asarray(o.origin)
            summary.SetBounds(low[0], high[0], low[1], high[1], low[2], high[2])
        summary.SetNumberOfElements(CELLS, int(np.count_nonzero(o.is_leaf)))
        for name, values in o.fields.items():
            summary.AddArray(name, CELLS, getattr(values, "_vector_n", 0) or 1,
                             _VTK_TYPE.get(str(values.dtype), VTK_DOUBLE))
        return True

    def OnComputeRange(self, name, association, component):
        """The range of a scalar field's visible leaves (``tack.dataset.statistics``,
        over every rank)."""
        o = self.dataset
        if o is None or association != CELLS or name not in o.fields or component > 0:
            return None
        from tack.dataset.algorithms.statistics import statistics

        s = statistics(o, name)
        return (float(s.min), float(s.max))

    def OnGetConvertedDataObjectType(self):
        return VTK_HYPER_TREE_GRID

    def OnConvertTo(self, output):
        from tack.interop.vtk import _octree_to_htg

        if self.dataset is None:
            return False
        output.ShallowCopy(_octree_to_htg(self.dataset))
        return True


class TackOctreeReader(VTKPythonAlgorithmBase):
    """An octree ``.bp`` file's fields as a ``vtkTackOctree``, on Tack's default
    device."""

    def __init__(self, file_name=None, fields=None):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=0, nOutputPorts=1,
                                        outputType="vtkTackOctree")
        self.file_name = file_name
        self.fields = fields

    def SetFileName(self, name):
        if name != self.file_name:
            self.file_name = name
            self.Modified()

    def RequestDataObject(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        if not isinstance(info.Get(vtkDataObject.DATA_OBJECT()), vtkTackOctree):
            info.Set(vtkDataObject.DATA_OBJECT(), vtkTackOctree())
        return 1

    def RequestData(self, request, inInfo, outInfo):
        output = vtkTackOctree.GetData(outInfo)
        output.dataset = oio.read_octree(self.file_name, fields=self.fields,
                                         device=tack.get_default_device())
        return 1


class TackOctreeLimitDepth(VTKPythonAlgorithmBase):
    """``octree_filters.limit_depth``: a Tack algorithm between Tack objects."""

    def __init__(self, depth=2):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=1, inputType="vtkTackOctree",
                                        nOutputPorts=1, outputType="vtkTackOctree")
        self.depth = depth

    def SetDepth(self, depth):
        if depth != self.depth:
            self.depth = depth
            self.Modified()

    def RequestDataObject(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        if not isinstance(info.Get(vtkDataObject.DATA_OBJECT()), vtkTackOctree):
            info.Set(vtkDataObject.DATA_OBJECT(), vtkTackOctree())
        return 1

    def RequestData(self, request, inInfo, outInfo):
        source = vtkTackOctree.GetData(inInfo[0])
        vtkTackOctree.GetData(outInfo).dataset = \
            octree_filters.limit_depth(source.dataset, self.depth)
        return 1



class TackOctreeExtractBox(VTKPythonAlgorithmBase):
    """``octree_filters.extract_box``: the trees meeting a box, Tack in, Tack out."""

    def __init__(self, lower=None, upper=None):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=1, inputType="vtkTackOctree",
                                        nOutputPorts=1, outputType="vtkTackOctree")
        self.lower, self.upper = lower, upper

    def RequestDataObject(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        if not isinstance(info.Get(vtkDataObject.DATA_OBJECT()), vtkTackOctree):
            info.Set(vtkDataObject.DATA_OBJECT(), vtkTackOctree())
        return 1

    def RequestData(self, request, inInfo, outInfo):
        source = vtkTackOctree.GetData(inInfo[0])
        vtkTackOctree.GetData(outInfo).dataset = \
            octree_filters.extract_box(source.dataset, self.lower, self.upper)
        return 1

def summary_of(data):
    """``data``'s summary, as ParaView's data information would ask for it."""
    from vtkmodules.vtkCommonDataModel import vtkDataObjectSummary

    summary = vtkDataObjectSummary()
    summary.Initialize()
    data.Describe(summary)
    return summary


def octree_volume_mapper(name, amr_volume, **renderer_options):
    """``TackVolumeMapper`` (the AMR session's, from ``amr_volume``) whose renderer
    is made from the octree its input holds, again whenever the input changes."""
    import sys

    sys.path.insert(0, amr_volume)
    from tack_volume_mapper import TackVolumeMapper

    from tack.dataset import octree_volume as ov

    class TackOctreeVolumeMapper(TackVolumeMapper):
        def __init__(self):
            TackVolumeMapper.__init__(self, None, renderer=_Empty())
            self.name = name
            self._made = (None, -1)

        def _renderer(self):
            self.GetInputAlgorithm().UpdateInformation()
            self.GetInputAlgorithm().Update()
            data = self.GetInputDataObject(0, 0)
            if not isinstance(data, vtkTackOctree) or data.dataset is None:
                return False
            if self._made != (id(data.dataset), data.GetMTime()):
                options = {"blend": 2, "macrocells": 256, "divide": 2, "balanced": 1,
                           **renderer_options}
                self.tack = ov.OctreeRenderer(data.dataset, self.name, amr_volume, **options)
                self.SetBounds(*self.tack.bounds)
                self._made = (id(data.dataset), data.GetMTime())
            return True

        def prepare(self):
            """Update the input and take its bounds (before a camera reset)."""
            return self._renderer()

        def RenderImage(self, renderer, volume):
            if self._renderer():
                TackVolumeMapper.RenderImage(self, renderer, volume)

    return TackOctreeVolumeMapper()


class _Empty:
    """A stand-in renderer until the input is there."""

    bounds = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    cell = 1.0

