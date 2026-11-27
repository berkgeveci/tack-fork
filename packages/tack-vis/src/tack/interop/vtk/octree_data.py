# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack octrees in VTK pipelines as ``vtkExternalDataObject``s (study,
``study/octree-filters``; needs a VTK with ``vtkExternalDataObject``, VTK branch
``external-data-object``).

VTK sees only what its machinery needs (the vault's Python data objects proposal,
"The C++ layer's minimal API"): the object's life (``vtkPythonDataObject``), a
summary (``OnDescribe``), a range when asked (``OnComputeRange``) and a conversion
to VTK data (``OnConvertTo``, which ``vtkExternalDataToDataObject`` calls). The
readers, the filters and the volume mapper read the ``OctreeDataSet`` the object
holds.

- ``vtkTackOctreeDataSet``: an ``OctreeDataSet`` (its cells, for VTK, are its
  leaves; its fields cell data), converted to a ``vtkHyperTreeGrid``; a
  ``data_objects.vtkTackDataSet``.
- ``TackOctreeReader``: an octree ``.bp`` file, or a directory of them (one step a
  file), as a ``vtkTackOctreeDataSet``.
- ``TackOctreeLimitDepth``, ``TackOctreeExtractBox``, ``TackOctreeThreshold``,
  ``TackOctreeClumps``: Tack's octree filters, octree in, octree out; their
  properties are ``Parameter``s, as the other wrappers'.
- ``TackOctreeContour``, ``TackOctreePlaneCut``: an octree in, a surface out, as a
  ``vtkUnstructuredGrid`` (``dataset_to_vtk``): surfaces are small, and VTK draws
  and filters them as they are.
- ``octree_volume_mapper()``: a ``vtkPythonWebGPUVolumeMapper`` that renders its
  input octree with Tack's march, for a volume representation's mapper delegate
  (``vtkVolumeRepresentation.SetMapperDelegate``).
"""

import os
import re
from pathlib import Path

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
    vtkDataArraySelection,
)
from vtkmodules.vtkCommonDataModel import vtkDataObject

from tack.interop.vtk.algorithms import Parameter
from tack.interop.vtk.data_objects import vtkPythonDataObject, vtkTackDataSet

__all__ = ["TackOctreeClumps", "TackOctreeContour", "TackOctreeExtractBox",
           "TackOctreeLimitDepth", "TackOctreePlaneCut", "TackOctreeReader",
           "TackOctreeThreshold", "available", "octree_volume_mapper",
           "vtkTackOctreeDataSet"]

_VTK_TYPE = {"f32": VTK_FLOAT, "f64": VTK_DOUBLE, "i32": VTK_INT, "i64": VTK_LONG_LONG,
             "u8": VTK_UNSIGNED_CHAR, "u32": VTK_UNSIGNED_INT, "u64": VTK_UNSIGNED_LONG_LONG}
CELLS = vtkDataObject.FIELD_ASSOCIATION_CELLS


def available():
    """None when this VTK can carry octrees, else why not."""
    if vtkPythonDataObject is None:
        return "this VTK has no vtkPythonDataObject (FiltersPython)"
    if not hasattr(vtkPythonDataObject, "Describe"):
        return "this VTK's vtkPythonDataObject is no vtkExternalDataObject"
    return None


class vtkTackOctreeDataSet(vtkTackDataSet):
    """An ``OctreeDataSet`` in a VTK pipeline: for VTK, its cells are its leaves and
    its fields cell data."""

    kind = "tack.octree"

    def OnGetActualMemorySize(self):
        o = self.dataset
        if o is None:
            return 0
        held = [o.tree, o.level, o.key, o.marks, *o.fields.values()]
        return sum(a.nbytes for a in held) // 1024

    def _summary(self):
        """``(bounds or None, leaves, [(name, components, VTK type)])``."""
        from tack.dataset.octree import _root_cells

        o = self.dataset
        lo, size = _root_cells(o.roots)
        held = np.unique(o._tree)
        bounds = None
        if len(held):
            low = lo[held].min(axis=0) + np.asarray(o.origin)
            high = (lo[held] + size[held]).max(axis=0) + np.asarray(o.origin)
            bounds = [float(v) for pair in zip(low, high) for v in pair]
        arrays = [(name, getattr(values, "_vector_n", 0) or 1,
                   _VTK_TYPE.get(str(values.dtype), VTK_DOUBLE))
                  for name, values in o.fields.items()]
        return bounds, int(np.count_nonzero(o.is_leaf)), arrays

    def OnDescribe(self, summary):
        if self.dataset is None:
            return False
        bounds, leaves, arrays = self.cached("summary", self._summary)
        summary.SetKind(self.kind)
        if bounds is not None:
            summary.SetBounds(*bounds)
        summary.SetNumberOfElements(CELLS, leaves)
        for name, components, vtk_type in arrays:
            summary.AddArray(name, CELLS, components, vtk_type)
        return True

    def OnComputeRange(self, name, association, component):
        """The range of a scalar field's visible leaves (``statistics``, over every
        rank the octree's world holds), computed once per field."""
        from tack.dataset.algorithms.statistics import statistics

        o = self.dataset
        if o is None or association != CELLS or name not in o.fields or component > 0:
            return None

        def compute():
            s = statistics(o, name)
            return (float(s.min), float(s.max))

        return self.cached(("range", name), compute)

    def OnGetConvertedDataObjectType(self):
        return VTK_HYPER_TREE_GRID

    def OnConvertTo(self, output):
        from tack.interop.vtk import _octree_to_htg

        if self.dataset is None:
            return False
        output.ShallowCopy(_octree_to_htg(self.dataset))
        return True


def _octree_output(outInfo):
    info = outInfo.GetInformationObject(0)
    if not isinstance(info.Get(vtkDataObject.DATA_OBJECT()), vtkTackOctreeDataSet):
        info.Set(vtkDataObject.DATA_OBJECT(), vtkTackOctreeDataSet())
    return 1


# -- the reader ---------------------------------------------------------------------------


def _steps_of(path):
    """``(files, times)``: a directory's ``.bp`` octrees in the order of the number in
    their names (a cycle, ``pv_insitu_15159.bp``), each a step at that number; a file
    alone at time 0."""
    path = Path(path)
    if not path.is_dir() or path.suffix == ".bp":          # an ADIOS2 file is a directory
        return [path], [0.0]
    files = [p for p in path.iterdir() if p.suffix == ".bp"]
    number = [int(m.group(1)) if (m := re.search(r"(\d+)\D*$", p.stem)) else None
              for p in files]
    if all(n is not None for n in number) and len(set(number)) == len(number):
        order = sorted(range(len(files)), key=number.__getitem__)
        return [files[k] for k in order], [float(number[k]) for k in order]
    files.sort()
    return files, [float(k) for k in range(len(files))]


def _field_names(path):
    from adios2 import Stream

    with Stream(str(path), "r") as s:
        for _ in s.steps():
            return [n for n in s.read_attribute("fields") if n]
    return []


class TackOctreeReader(VTKPythonAlgorithmBase):
    """An octree ``.bp`` file (``tack.dataset.octree_io``), or a directory of them,
    one step a file in the order of the number in their names, as a
    ``vtkTackOctreeDataSet`` on Tack's default device. ``fields`` selects the fields
    (all by default). Every process reads the whole step (piece requests are not
    yet split)."""

    def __init__(self):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=0, nOutputPorts=1,
                                        outputType="vtkTackOctreeDataSet")
        self._file_name = None
        self._files, self._times = [], []
        self._fields = vtkDataArraySelection()
        self._fields.AddObserver("ModifiedEvent", lambda *_: self.Modified())
        self._read = (None, None)

    @property
    def file_name(self):
        return self._file_name

    @file_name.setter
    def file_name(self, path):
        path = os.path.expanduser(str(path)) if path else None
        if path != self._file_name:
            self._file_name = path
            self._files, self._times = _steps_of(path) if path else ([], [])
            self._fields.RemoveAllArrays()
            for name in _field_names(self._files[0]) if self._files else []:
                self._fields.AddArray(name, True)
            self._read = (None, None)
            self.Modified()

    def SetFileName(self, path):
        self.file_name = path

    @property
    def fields(self):
        """The fields to read (a vtkDataArraySelection, filled from the file)."""
        return self._fields

    @property
    def times(self):
        return list(self._times)

    def RequestDataObject(self, request, inInfo, outInfo):
        return _octree_output(outInfo)

    def RequestInformation(self, request, inInfo, outInfo):
        from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

        info = outInfo.GetInformationObject(0)
        info.Remove(SDDP.TIME_STEPS())
        info.Remove(SDDP.TIME_RANGE())
        if len(self._times) > 1:
            info.Set(SDDP.TIME_STEPS(), self._times, len(self._times))
            info.Set(SDDP.TIME_RANGE(), [self._times[0], self._times[-1]], 2)
        return 1

    def RequestData(self, request, inInfo, outInfo):
        from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

        import tack
        from tack.dataset import octree_io

        if not self._files:
            raise RuntimeError("TackOctreeReader: no file name")
        info = outInfo.GetInformationObject(0)
        step = 0
        if info.Has(SDDP.UPDATE_TIME_STEP()) and len(self._times) > 1:
            t = info.Get(SDDP.UPDATE_TIME_STEP())
            step = int(np.argmin(np.abs(np.asarray(self._times) - t)))
        names = [self._fields.GetArrayName(i) for i in range(self._fields.GetNumberOfArrays())
                 if self._fields.GetArraySetting(i)]
        key = (step, tuple(names))
        if self._read[0] != key:
            dataset = octree_io.read_octree(self._files[step], fields=names,
                                            device=tack.get_default_device())
            self._read = (key, dataset)
        output = vtkTackOctreeDataSet.GetData(outInfo)
        output.dataset = self._read[1]
        if len(self._times) > 1:
            output.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), self._times[step])
        return 1


# -- filters --------------------------------------------------------------------------------


class _OctreeFilter(VTKPythonAlgorithmBase):
    """An octree in, an octree out (``compute``)."""

    def __init__(self, **parameters):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=1,
                                        inputType="vtkTackOctreeDataSet", nOutputPorts=1,
                                        outputType="vtkTackOctreeDataSet")
        for name, value in parameters.items():
            setattr(self, name, value)

    def RequestDataObject(self, request, inInfo, outInfo):
        return _octree_output(outInfo)

    def RequestData(self, request, inInfo, outInfo):
        source = vtkTackOctreeDataSet.GetData(inInfo[0])
        if source is None or source.dataset is None:
            raise RuntimeError(f"{type(self).__name__}: the input holds no octree")
        vtkTackOctreeDataSet.GetData(outInfo).dataset = self.compute(source.dataset)
        return 1


class TackOctreeLimitDepth(_OctreeFilter):
    """The octree down to ``depth`` levels below its roots: deeper leaves are merged
    into their ancestors at that level (``octree_filters.limit_depth``)."""

    depth = Parameter(4, "the deepest level kept")

    def compute(self, octree):
        from tack.dataset import octree_filters

        return octree_filters.limit_depth(octree, int(self.depth))


class TackOctreeExtractBox(_OctreeFilter):
    """The trees meeting the box from ``lower`` to ``upper``
    (``octree_filters.extract_box``)."""

    lower = Parameter(None, "the box's lower corner (x, y, z)")
    upper = Parameter(None, "the box's upper corner (x, y, z)")

    def compute(self, octree):
        from tack.dataset import octree_filters

        if self.lower is None or self.upper is None:
            return octree
        return octree_filters.extract_box(octree, list(self.lower), list(self.upper))


def _field_of(octree, name):
    """``name``, or the octree's first field when not given."""
    if name:
        if name not in octree.fields:
            raise ValueError(f"no field {name!r}; the octree has {', '.join(octree.fields)}")
        return name
    if not octree.fields:
        raise ValueError("the octree has no fields")
    return next(iter(octree.fields))


class TackOctreeThreshold(_OctreeFilter):
    """The leaves whose ``field`` is outside ``[lower, upper]`` hidden
    (``octree_filters.threshold``): the volume draws only the rest."""

    field = Parameter(None, "the cell field (the octree's first by default)")
    lower = Parameter(0.0, "the least value kept")
    upper = Parameter(1.0, "the greatest value kept")

    def compute(self, octree):
        from tack.dataset import octree_filters

        return octree_filters.threshold(octree, _field_of(octree, self.field),
                                        float(self.lower), float(self.upper))


class TackOctreeClumps(_OctreeFilter):
    """The connected pieces of the leaves whose ``field`` is in ``[lower, upper]``
    (through the faces between them), as a field ``clump``: each piece's number
    from 0, -1 elsewhere (``octree_clumps.clumps``)."""

    field = Parameter(None, "the cell field (the octree's first by default)")
    lower = Parameter(0.0, "the least value of a clump")
    upper = Parameter(1.0, "the greatest value of a clump")

    def compute(self, octree):
        from tack.dataset.octree_clumps import clumps

        return clumps(octree, _field_of(octree, self.field), float(self.lower),
                      float(self.upper))


class _OctreeToSurface(VTKPythonAlgorithmBase):
    """An octree in, a surface out (``compute`` gives a Tack ``DataSet``), as a
    ``vtkUnstructuredGrid``."""

    def __init__(self, **parameters):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=1,
                                        inputType="vtkTackOctreeDataSet", nOutputPorts=1,
                                        outputType="vtkUnstructuredGrid")
        for name, value in parameters.items():
            setattr(self, name, value)

    def RequestData(self, request, inInfo, outInfo):
        from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid

        from tack.interop.vtk import dataset_to_vtk

        source = vtkTackOctreeDataSet.GetData(inInfo[0])
        if source is None or source.dataset is None:
            raise RuntimeError(f"{type(self).__name__}: the input holds no octree")
        made = dataset_to_vtk(self.compute(source.dataset))
        vtkUnstructuredGrid.GetData(outInfo).ShallowCopy(made)
        return 1


class TackOctreeContour(_OctreeToSurface):
    """The surface where the cell field ``field`` is ``value``
    (``octree_contour.contour``: from the dual cells it crosses alone), its points
    carrying the field. The field's ranges are kept for the input, so another
    value costs only the surface."""

    field = Parameter(None, "the cell field (the octree's first by default)")
    value = Parameter(0.5, "the value of the surface")

    def compute(self, octree):
        from tack.dataset import octree_contour

        name = _field_of(octree, self.field)
        kept = getattr(self, "_ranges", None)
        if kept is None or kept[0] is not octree or kept[1] != name:
            kept = (octree, name, octree_contour.ranges(octree, name))
            self._ranges = kept
        return octree_contour.contour(octree, name, float(self.value), kept[2])


class TackOctreePlaneCut(_OctreeToSurface):
    """The plane through ``origin`` with ``normal`` (world coordinates) through the
    visible leaves (``octree_cut.plane_cut``): a polygon per leaf it crosses, every
    field as cell data, exact (nothing interpolated)."""

    origin = Parameter([0.0, 0.0, 0.0], "a point of the plane")
    normal = Parameter([1.0, 0.0, 0.0], "the plane's normal")

    def compute(self, octree):
        from tack.dataset.octree_cut import plane_cut

        return plane_cut(octree, [float(v) for v in self.origin],
                         [float(v) for v in self.normal])


# -- drawing --------------------------------------------------------------------------------


def octree_volume_mapper(amr_volume=None, **renderer_options):
    """A ``vtkPythonWebGPUVolumeMapper`` (VTK's WebGPU renderer) whose picture Tack
    renders from its input, a ``vtkTackOctreeDataSet``: the field its array name gives
    (the representation sets it), through the volume property's transfer functions.
    For ``vtkVolumeRepresentation.SetMapperDelegate``. ``amr_volume``: the AMR volume
    work's tools (``tack_march``, ``tack_composite``), by default ``TACK_AMR_VOLUME``.

    The volume property's opacity unit distance is counted in the octree's finest
    cells (VTK's default, 1, is one).

    ``second_array`` (a field name, or None) adds a second field to the same march,
    classified by ``second_functions`` (a ``vtkColorTransferFunction`` and a
    ``vtkPiecewiseFunction``) and blended with the first by their opacities at
    each sample: two volumes that overlap, drawn as one (the Deep Water Impact
    tools' ``two_fields.TwoFields``, found beside ``amr_volume`` or at
    ``TACK_TWO_FIELDS``). While the camera moves (the window's desired
    update rate at least 1) the picture is half the size, with longer steps.

    ``progressive`` (off by default) draws a still frame a part a render: each render
    marches bands of rows (``1 / bands`` of the picture each) until ``part_ms`` have
    passed, and shows the rows done and the last
    moving picture, scaled up, for the rest, and sets ``pending`` while rows are
    left. An application renders again while ``pending`` (on a later turn of its
    event loop, so that a press can come first: the next render is then a moving
    one, which gives the still frame up). A finished still frame is kept: drawn
    again for the same view, data and functions, it costs no march."""
    import time

    from vtkmodules.util.vtkWebGPUVolumeMapper import VTKPythonWebGPUVolumeMapperBase
    from vtkmodules.vtkCommonCore import vtkFloatArray

    from tack.dataset import octree_volume

    amr_volume = amr_volume or os.environ.get("TACK_AMR_VOLUME")
    if not amr_volume:
        raise RuntimeError("octree_volume_mapper: give amr_volume or set TACK_AMR_VOLUME "
                           "(the AMR volume work's tools: tack_march, tack_composite)")
    options = {"blend": 2, "macrocells": 256, "divide": 2, "balanced": 1, **renderer_options}

    class TackOctreeVolumeMapper(VTKPythonWebGPUVolumeMapperBase):
        def __init__(self):
            VTKPythonWebGPUVolumeMapperBase.__init__(self)
            #: Still frames in bands of rows (see octree_volume_mapper).
            self.progressive = False
            self.bands = 32
            self.part_ms = 80.0
            #: Whether a progressive still frame has rows left.
            self.pending = False
            self._still = None                 # (key, picture bottom row first, rows done)
            self.tack = None
            self._made = None
            self._table = (None, None, None, None)
            self._image = None
            self.sample_distance = 0.5
            self.interactive_sample_distance = 1.0
            self.interactive_steps = 400
            self.interactive_scale = 0.5
            self.table_size = 256
            #: A second field drawn in the same march, and its transfer functions.
            self.second_array = None
            self.second_functions = None
            self._second = (None, None)
            #: The last frame's parts, in ms.
            self.timings = {}

        def _renderer(self):
            data = self.GetInputDataObject(0, 0)
            if not isinstance(data, vtkTackOctreeDataSet) or data.dataset is None:
                return None
            fields = list(data.dataset.fields)
            name = self.GetArrayName() or (fields[0] if fields else None)
            if name not in fields:
                return None
            second = self.second_array if self.second_array in fields else None
            if second == name:
                second = None
            key = (id(data.dataset), name, second)
            if self._made != key:
                if second is None:
                    self.tack = octree_volume.OctreeRenderer(data.dataset, name, amr_volume,
                                                             **options)
                else:
                    self.tack = _two_fields()(data.dataset, name, second, amr_volume,
                                              macrocells=options["macrocells"])
                self._made = key
                self._table = (None, None, None, None)
                self._second = (None, None)
            return self.tack

        def _second_table(self):
            """The second field's ``(table, lo, hi)``, from ``second_functions``."""
            color, opacity = self.second_functions
            key = (color.GetMTime(), opacity.GetMTime(), self.table_size, self._made)
            if self._second[0] != key:
                lo = min(color.GetRange()[0], opacity.GetRange()[0])
                hi = max(color.GetRange()[1], opacity.GetRange()[1])
                table = self.tack.table(color, opacity, lo, hi, self.table_size)
                self._second = (key, (table, lo, hi))
            return self._second[1]

        def _functions(self, volume):
            prop = volume.GetProperty()
            color, opacity = prop.GetRGBTransferFunction(0), prop.GetScalarOpacity(0)
            key = (color.GetMTime(), opacity.GetMTime(), self.table_size, self._made)
            if self._table[0] != key:
                lo = min(color.GetRange()[0], opacity.GetRange()[0])
                hi = max(color.GetRange()[1], opacity.GetRange()[1])
                self._table = (key, self.tack.table(color, opacity, lo, hi, self.table_size),
                               lo, hi)
            return self._table[1:]

        def RenderImage(self, renderer, volume):
            t0 = time.perf_counter()
            if self._renderer() is None:
                return
            w, h = self.GetDepthSize()
            depth = None
            if w > 0:
                depth = np.asarray(self.GetDepth()).reshape(h, w)[::-1]       # top row first
            else:
                w, h = renderer.GetSize()
            table, lo, hi = self._functions(volume)
            if self._made[2] is not None:
                if self.second_functions is None:
                    return
                self.tack.second = self._second_table()
            unit = volume.GetProperty().GetScalarOpacityUnitDistance(0)   # finest cells
            moving = renderer.GetRenderWindow().GetDesiredUpdateRate() >= 1.0
            draw = {"sample_distance": self.sample_distance}
            size = (w, h)
            if moving:
                b = self.tack.bounds
                diagonal = float(np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]]))
                draw = {"sample_distance": self.interactive_sample_distance,
                        "min_step": diagonal / self.interactive_steps, "jitter": 1.0}
                step = max(round(1.0 / self.interactive_scale), 1)
                if step > 1 and depth is not None:
                    depth = depth[::step, ::step]
                    size = (depth.shape[1], depth.shape[0])
                elif step > 1:
                    size = (max(w // step, 1), max(h // step, 1))
            camera = renderer.GetActiveCamera()
            if self.progressive and not moving:
                self._band(camera, w, h, table, lo, hi, depth, unit, draw, t0)
                return
            self.pending, self._still = False, None
            picture = self.tack.render(camera, size, table, lo, hi, depth,
                                       unit_distance=unit, aspect=w / h, **draw)
            # VTK's rows start at the bottom. The array is kept until the next frame.
            self._image = np.ascontiguousarray(picture[::-1]).reshape(-1, 4)
            self._image_size = size
            self.SetImage(vtkFloatArray(self._image), size[0], size[1])
            self.timings = {"march_ms": self.tack.timings.get("march_ms"),
                            "render_image_ms": 1000 * (time.perf_counter() - t0),
                            "size": size, "moving": moving}

        def _band(self, camera, w, h, table, lo, hi, depth, unit, draw, t0):
            """The next band of a progressive still frame (see octree_volume_mapper)."""
            m = camera.GetCompositeProjectionTransformMatrix(w / h, 0, 1)
            key = (tuple(m.GetElement(i, j) for i in range(4) for j in range(4)), w, h,
                   self._made, self._table[0], self._second[0], unit,
                   None if depth is None else float(depth.sum()))
            if self._still is None or self._still[0] != key:
                self._still = (key, self._base(w, h), 0)
            key, picture, done = self._still
            march_ms = 0.0
            # Small bands until the part's time is up: a row costs what the volume
            # behind it does (empty sky next to nothing, the plume ten times more),
            # so the time is measured, not predicted.
            rows = max(-(-h // max(self.bands, 1)), 16)
            start = time.perf_counter()
            while done < h and 1000 * (time.perf_counter() - start) < self.part_ms:
                end = min(h, done + rows)
                band = self.tack.render(_Band(camera, done, end, h), (w, end - done), table,
                                        lo, hi, None if depth is None else depth[done:end],
                                        unit_distance=unit, aspect=w / h, **draw)
                march_ms += self.tack.timings.get("march_ms", 0.0)
                picture[h - end:h - done] = band[::-1]       # VTK's rows: bottom first
                done = end
            self._still = (key, picture, done)
            self.pending = done < h
            self._image, self._image_size = picture.reshape(-1, 4), (w, h)
            self.SetImage(vtkFloatArray(self._image), w, h)
            self.timings = {"march_ms": march_ms,
                            "render_image_ms": 1000 * (time.perf_counter() - t0),
                            "size": (w, h), "moving": False, "rows": (done, h)}

        def _base(self, w, h):
            """What a progressive still frame starts from: the last picture (a moving
            one, mostly), scaled to ``w`` by ``h``, bottom row first; else nothing."""
            if self._image is None:
                return np.zeros((h, w, 4), np.float32)
            sw, sh = self._image_size
            last = self._image.reshape(sh, sw, 4)
            rows = (np.arange(h) * sh) // h
            cols = (np.arange(w) * sw) // w
            return np.ascontiguousarray(last[rows][:, cols], np.float32)

    class _Band:
        """A camera that sees rows ``first`` to ``end`` (from the top) of what
        ``camera`` sees in a picture ``rows`` high: its projection narrowed to them,
        so a march of a picture ``end - first`` rows high draws just those rows."""

        def __init__(self, camera, first, end, rows):
            self.camera, self.first, self.end, self.rows = camera, first, end, rows

        def GetCompositeProjectionTransformMatrix(self, aspect, near, far):
            from vtkmodules.vtkCommonMath import vtkMatrix4x4

            m = self.camera.GetCompositeProjectionTransformMatrix(aspect, near, far)
            # The band's y in [-1, 1] is the full picture's y in [bottom, top].
            scale = (self.end - self.first) / self.rows
            centre = 1.0 - (self.first + self.end) / self.rows
            narrow = vtkMatrix4x4()
            narrow.SetElement(1, 1, 1.0 / scale)
            narrow.SetElement(1, 3, -centre / scale)
            out = vtkMatrix4x4()
            vtkMatrix4x4.Multiply4x4(narrow, m, out)
            return out

    def _two_fields():
        import sys

        found = os.environ.get("TACK_TWO_FIELDS") or os.path.dirname(os.path.abspath(amr_volume))
        for path in (amr_volume, found):
            if path not in sys.path:
                sys.path.insert(0, path)
        from two_fields import TwoFields

        return TwoFields

    return TackOctreeVolumeMapper()
