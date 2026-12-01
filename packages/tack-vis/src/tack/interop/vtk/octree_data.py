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
- ``TackOctreeLazyReader``: the same files, read as the pipeline asks: its
  information tells every step's pieces (``FIELDS``, ``PIECE_RANGES``, ...), and it
  reads only the fields the consumers request (``FIELDS_REQUEST``); see "Field
  requests".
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
from collections import OrderedDict
from pathlib import Path

import numpy as np
from vtkmodules.util import keys as _keys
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

__all__ = [
    "FIELDS",
    "FIELDS_REQUEST",
    "FIELD_ASSOCIATIONS",
    "PIECE_BOUNDS",
    "PIECE_NODES",
    "PIECE_RANGES",
    "STEP_PIECES",
    "TackOctreeClumps",
    "TackOctreeContour",
    "TackOctreeExtractBox",
    "TackOctreeLazyReader",
    "TackOctreeLimitDepth",
    "TackOctreePlaneCut",
    "TackOctreeReader",
    "TackOctreeThreshold",
    "add_fields",
    "available",
    "available_fields",
    "field_associations",
    "octree_volume_mapper",
    "pieces",
    "request_fields",
    "request_unavailable",
    "requested_fields",
    "takes_requests",
    "vtkTackOctreeDataSet",
]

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
        # Read whenever VTK executes the reader; nothing kept besides the output, which
        # VTK initializes (its dataset dropped) before executing: the step read before
        # is not held while the next is read.
        output = vtkTackOctreeDataSet.GetData(outInfo)
        output.dataset = octree_io.read_octree(self._files[step], fields=names,
                                               device=tack.get_default_device())
        if len(self._times) > 1:
            output.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), self._times[step])
        return 1


# -- filters --------------------------------------------------------------------------------


# -- field requests -------------------------------------------------------------------------
#
# Information keys after the pipeline primer's (berkgeveci.github.io, 2014, parts 2 and
# 3), so that a reader reads only the fields its consumers draw or compute with. They
# need VTK's vector request and meta-data key types (VTK branch ``request-keys``):
#
# - Downstream, in RequestInformation: meta-data keys, which VTK's pipeline copies
#   from each input to each output by itself. ``FIELDS`` names the fields the reader
#   can give, ``FIELD_ASSOCIATIONS`` where each will be in this output ("cell" in the
#   octree; a filter that moves them rewrites it in its RequestInformation, as the
#   contour does to "point"); per piece (block) of every step, in step order: ``STEP_PIECES`` (the
#   pieces of each step), ``PIECE_NODES``, ``PIECE_BOUNDS`` (six a piece, world
#   coordinates) and ``PIECE_RANGES`` (two a field a piece, in the order of
#   ``FIELDS``; NaN for an empty piece). What a consumer can ask for, before anything
#   is read.
# - Upstream, in RequestUpdateExtent: ``FIELDS_REQUEST``, a string vector request key,
#   which VTK copies from each output to each input by itself and stores with the
#   data it produced: a request that differs runs the algorithm again, the same one
#   does not. A consumer sets it on its input's information (the producer's output
#   information) before updating (``request_fields``); a filter that needs a field
#   adds it to the request in its own RequestUpdateExtent (``add_fields``), after VTK
#   copied the request from its output. Names are sorted, so the same set is the same
#   request; no field is no key.

_HAS_REQUEST_KEYS = hasattr(_keys, "StringVectorRequestKey")
if _HAS_REQUEST_KEYS:
    FIELDS = _keys.MakeKey(_keys.StringVectorMetaDataKey, "FIELDS", "TackFields")
    FIELD_ASSOCIATIONS = _keys.MakeKey(_keys.StringVectorMetaDataKey, "FIELD_ASSOCIATIONS",
                                       "TackFields")
    STEP_PIECES = _keys.MakeKey(_keys.IntegerVectorMetaDataKey, "STEP_PIECES", "TackFields")
    PIECE_NODES = _keys.MakeKey(_keys.IntegerVectorMetaDataKey, "PIECE_NODES", "TackFields")
    PIECE_BOUNDS = _keys.MakeKey(_keys.DoubleVectorMetaDataKey, "PIECE_BOUNDS", "TackFields")
    PIECE_RANGES = _keys.MakeKey(_keys.DoubleVectorMetaDataKey, "PIECE_RANGES", "TackFields")
    FIELDS_REQUEST = _keys.MakeKey(_keys.StringVectorRequestKey, "FIELDS_REQUEST", "TackFields")
else:
    FIELDS = FIELD_ASSOCIATIONS = STEP_PIECES = PIECE_NODES = PIECE_BOUNDS = None
    PIECE_RANGES = FIELDS_REQUEST = None


def step_index(times, time):
    """The step a time shows: the last at or before it, else the first (VTK readers'
    convention, and the app's stand-in's). One lookup for the read, the ranges and
    the bounds, so that one summary never describes two steps."""
    times = np.asarray(times, np.float64)
    if time is None or not len(times):
        return 0
    return max(int(np.searchsorted(times, float(time), side="right")) - 1, 0)


def request_unavailable():
    """None when this VTK has the key types field requests need, else why not."""
    if _HAS_REQUEST_KEYS:
        return None
    return "this VTK has no vector request and meta-data keys (VTK branch request-keys)"


def _strings(info, key):
    return [key.Get(info, i) for i in range(key.Length(info))]


def request_fields(info, names):
    """Ask through pipeline information ``info`` (an output's) for the fields
    ``names`` (none: no request)."""
    info.Remove(FIELDS_REQUEST)
    for name in sorted({str(n) for n in names if n}):
        FIELDS_REQUEST.Append(info, name)


def requested_fields(info):
    """The fields asked for through ``info``: a sorted tuple, empty when nothing was
    asked."""
    if info is None or FIELDS_REQUEST is None or not info.Has(FIELDS_REQUEST):
        return ()
    return tuple(_strings(info, FIELDS_REQUEST))


def add_fields(outInfo, inInfo, names):
    """In a filter's RequestUpdateExtent: ask its input (``inInfo``) for what its
    output was asked for (``outInfo``) and ``names`` too."""
    request_fields(inInfo, (*requested_fields(outInfo), *names))


def field_associations(info):
    """Where each field the meta-data in ``info`` names will be in that output:
    ``{name: "cell" | "point"}`` ("cell" where it does not say)."""
    if not takes_requests(info):
        return {}
    names = _strings(info, FIELDS)
    told = _strings(info, FIELD_ASSOCIATIONS) if info.Has(FIELD_ASSOCIATIONS) else []
    return {n: (told[i] if i < len(told) else "cell") for i, n in enumerate(names)}


def _tell_associations(info, association):
    """Say on output information ``info`` that every field it names is at
    ``association``: in a filter's RequestInformation, after VTK copied the input's."""
    if not takes_requests(info):
        return
    info.Remove(FIELD_ASSOCIATIONS)
    for _ in _strings(info, FIELDS):
        FIELD_ASSOCIATIONS.Append(info, association)


def takes_requests(info):
    """Whether the producer of the output ``info`` describes takes field requests
    (its meta-data names its fields)."""
    return info is not None and FIELDS is not None and info.Has(FIELDS)


def pieces(info):
    """The per-piece meta-data in ``info``, as host arrays: ``{"fields": names,
    "time": (pieces,), "nodes": (pieces,), "bounds": (pieces, 6), "ranges": {name:
    (pieces, 2)}}`` over every step; None when ``info`` has none."""
    from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

    if not takes_requests(info):
        return None
    names = _strings(info, FIELDS)
    per_step = np.asarray(info.Get(STEP_PIECES), np.int64)
    times = (np.asarray(info.Get(SDDP.TIME_STEPS()), np.float64)
             if info.Has(SDDP.TIME_STEPS()) else np.zeros(len(per_step)))
    ranges = np.asarray(info.Get(PIECE_RANGES), np.float64).reshape(-1, max(len(names), 1), 2)
    return {"fields": names, "time": np.repeat(times[:len(per_step)], per_step),
            "nodes": np.asarray(info.Get(PIECE_NODES), np.int64),
            "bounds": np.asarray(info.Get(PIECE_BOUNDS), np.float64).reshape(-1, 6),
            "ranges": {name: ranges[:, f] for f, name in enumerate(names)}}


def available_fields(info, time=None):
    """The fields the meta-data in ``info`` names: ``{name: [min, max]}`` over the
    pieces of the step at ``time`` (the nearest step; every step when None), or None
    when ``info`` has none."""
    found = pieces(info)
    if found is None:
        return None
    rows = np.ones(len(found["time"]), bool)
    if time is not None and len(rows):
        steps = np.unique(found["time"])
        rows = found["time"] == steps[step_index(steps, time)]
    out = {}
    for name in found["fields"]:
        r = found["ranges"][name][rows]
        r = r[~np.isnan(r).any(axis=1)]
        out[name] = [float(r[:, 0].min()), float(r[:, 1].max())] if len(r) else [0.0, 0.0]
    return out


def _host_bytes(entry):
    """The bytes of a kept step's host arrays."""
    arrays = list(entry["fields"].values())
    if entry["structure"] is not None:
        arrays += [v for v in entry["structure"].values() if isinstance(v, np.ndarray)]
        arrays += list(entry["structure"]["axes"])
    return int(sum(a.nbytes for a in arrays))


def _tell_pieces(info, files):
    """Set the per-piece meta-data of the steps ``files`` on output information
    ``info``, read from the files' block meta-data (``octree_io.read_metadata``)."""
    from tack.dataset import octree_io

    steps = [octree_io.read_metadata(f) for f in files]
    names = list(dict.fromkeys(n for m in steps for n in m["fields"]))
    count = [len(m["nodes"]) for m in steps]
    for name in names:
        FIELDS.Append(info, name)
        FIELD_ASSOCIATIONS.Append(info, "cell")
    info.Set(STEP_PIECES, count, len(count))
    nodes = np.concatenate([m["nodes"] for m in steps]).astype(int)
    info.Set(PIECE_NODES, nodes.tolist(), len(nodes))
    bounds = np.concatenate([m["bounds"] for m in steps]).reshape(-1)
    info.Set(PIECE_BOUNDS, bounds.tolist(), len(bounds))
    ranges = np.stack([np.concatenate([m["ranges"].get(name, np.full((len(m["nodes"]), 2), np.nan))
                                       for m in steps]) for name in names], axis=1).reshape(-1)
    info.Set(PIECE_RANGES, ranges.tolist(), len(ranges))


class TackOctreeLazyReader(VTKPythonAlgorithmBase):
    """The files ``TackOctreeReader`` reads, read as the pipeline asks (see "Field
    requests"): ``file_name`` reads the steps' block meta-data only, which
    RequestInformation tells (``FIELDS``, ``PIECE_RANGES``, ...); RequestData reads the fields
    the consumers requested (``FIELDS_REQUEST``) and nothing more. Without a
    request, or with one of no field, the output holds no octree: nothing is read
    but the metadata.

    What it reads it keeps, up to ``cache_bytes`` (4 GiB by default; 0 keeps
    nothing): each step's structure and each field read of it, as host arrays, the
    least recently used step dropped first. A request reads only what is not kept, in
    one pass over the file, so a second field asked for reads that field alone and a
    step read before is not read again. The step's octree stays on the device with
    every field put there for it; each output is a view of it with the fields its
    request names, so branches asking for different fields each get theirs, the
    reader executing for each request at the cost of the fields' upload alone. Its
    octrees' geometry is made in f32 (``OctreeDataSet.geometry_dtype``), half f64's.
    ``release()`` drops what is kept, as a changed ``file_name`` does."""

    #: The bytes kept by default: a few steps of the Deep Water Impact preview (a step's
    #: structure about 0.5 GB, a field about 0.1 GB).
    DEFAULT_CACHE_BYTES = 4 << 30

    #: It answers field requests.
    takes_field_requests = True

    def __init__(self):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=0, nOutputPorts=1,
                                        outputType="vtkTackOctreeDataSet")
        self._file_name = None
        self._files, self._times = [], []
        self._told = None           # the steps' meta-data, an information object
        self._cache_bytes = self.DEFAULT_CACHE_BYTES
        # file -> {"structure": dict or None, "fields": {name: array}}, least recently
        # used first; and what it holds in bytes.
        self._kept = OrderedDict()
        self._kept_bytes = 0
        # The step on the device: (file, the octree with every field put there for it,
        # its views by field names), the views the outputs; a new step replaces it. The
        # same request gets the same view back, so a consumer that keeps work by its
        # input (a volume's renderer) keeps it while the reader executes for others.
        self._on_device = None
        #: What the last read took from the file: ``(fields, structure)``.
        self.last_read = None

    @property
    def file_name(self):
        return self._file_name

    @file_name.setter
    def file_name(self, path):
        path = os.path.expanduser(str(path)) if path else None
        if path != self._file_name:
            self._file_name = path
            self._files, self._times = _steps_of(path) if path else ([], [])
            self._told = None
            self.release()
            self.Modified()

    def SetFileName(self, path):
        self.file_name = path

    @property
    def cache_bytes(self):
        """The most bytes kept of what was read (0: nothing kept)."""
        return self._cache_bytes

    @cache_bytes.setter
    def cache_bytes(self, value):
        self._cache_bytes = max(int(value), 0)
        self._evict()

    @property
    def cached_bytes(self):
        """The bytes kept now."""
        return self._kept_bytes

    def release_device(self):
        """Drop the step's octree on the device (its views go with the outputs that
        hold them); what is kept on the host stays, so the next request builds it again
        without reading. An application's memory budget calls it before another step
        that would not fit beside this one."""
        self._on_device = None

    def release(self):
        """Drop what is kept of what was read, on the host and on the device."""
        self._kept.clear()
        self._kept_bytes = 0
        self._on_device = None

    @property
    def times(self):
        return list(self._times)

    def RequestDataObject(self, request, inInfo, outInfo):
        return _octree_output(outInfo)

    def RequestInformation(self, request, inInfo, outInfo):
        from vtkmodules.vtkCommonCore import vtkInformation
        from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

        if request_unavailable():
            raise RuntimeError(f"TackOctreeLazyReader: {request_unavailable()}")
        info = outInfo.GetInformationObject(0)
        info.Remove(SDDP.TIME_STEPS())
        info.Remove(SDDP.TIME_RANGE())
        for key in (FIELDS, FIELD_ASSOCIATIONS, STEP_PIECES, PIECE_NODES, PIECE_BOUNDS,
                    PIECE_RANGES):
            info.Remove(key)
        if len(self._times) > 1:
            info.Set(SDDP.TIME_STEPS(), self._times, len(self._times))
            info.Set(SDDP.TIME_RANGE(), [self._times[0], self._times[-1]], 2)
        if self._files:
            if self._told is None:      # read once a file name
                self._told = vtkInformation()
                _tell_pieces(self._told, self._files)
            for key in (FIELDS, FIELD_ASSOCIATIONS, STEP_PIECES, PIECE_NODES, PIECE_BOUNDS,
                        PIECE_RANGES):
                info.CopyEntry(self._told, key)
        return 1

    def _host_arrays(self, path, names):
        """The step's structure and the fields ``names``: what is kept, and the rest
        read in one pass over the file (and kept, within ``cache_bytes``)."""
        from tack.dataset import octree_io

        key = str(path)
        entry = self._kept.pop(key, None) or {"structure": None, "fields": {}}
        missing = [n for n in names if n not in entry["fields"]]
        need_structure = entry["structure"] is None
        if missing or need_structure:
            got = octree_io.read_host(path, missing, structure=need_structure)
            self.last_read = (tuple(missing), need_structure)
            if need_structure:
                entry["structure"] = got["structure"]
            entry["fields"].update(got["fields"])
        else:
            self.last_read = ((), False)
        out = {"structure": entry["structure"],
               "fields": {n: entry["fields"][n] for n in names}}
        self._kept_bytes -= entry.get("bytes", 0)
        entry["bytes"] = _host_bytes(entry)
        self._kept[key] = entry               # the most recently used
        self._kept_bytes += entry["bytes"]
        self._evict(keep=key)
        return out

    def _octree_with(self, path, names):
        """The step's octree on the device with (at least) the fields ``names``: the one
        kept there, the fields it lacks added (uploaded), or made of the host arrays.
        A request for other fields of the step shown so costs their upload alone, not
        the octree again: a reader feeding branches that ask for different fields
        executes for each, cheaply."""
        import tack
        from tack.dataset import octree_io

        key = str(path)
        kept = self._on_device[1] if self._on_device and self._on_device[0] == key else None
        if kept is not None:
            missing = [n for n in names if n not in kept.fields]
            if not missing:
                return kept
            host = self._host_arrays(path, missing)
            if octree_io.add_fields(kept, host["structure"], host["fields"]):
                return kept
            names = sorted({*kept.fields, *names})     # nodes reordered: made again
        host = self._host_arrays(path, names)
        octree = octree_io.build_octree(host["structure"], host["fields"],
                                        device=tack.get_default_device())
        # Its geometry (made by a cut or a contour, shared by every view) in f32: half
        # the memory of f64's, 1.9 GB rather than 3.7 for the preview's largest step.
        octree.geometry_dtype = tack.f32
        self._on_device = (key, octree, {}) if self._cache_bytes else None
        return octree

    def _view_of(self, path, names):
        """The view of the step's octree with the fields ``names``: the one made for
        them before, while the step's octree is the same, else a new one."""
        octree = self._octree_with(path, names)
        views = self._on_device[2] if self._on_device and self._on_device[1] is octree else {}
        view = views.get(tuple(names))
        if view is None:
            view = views[tuple(names)] = self._view(octree, names)
        return view

    @staticmethod
    def _view(octree, names):
        """``octree`` with the fields ``names`` alone (``OctreeDataSet.with_fields``):
        sharing its structure and what is derived from it, made once for all views."""
        return octree.with_fields(names)

    def _evict(self, keep=None):
        """Drop the least recently used steps until what is kept fits ``cache_bytes``
        (``keep``, the step being read, last: dropped too if it alone does not fit)."""
        for key in list(self._kept):
            if self._kept_bytes <= self._cache_bytes:
                break
            if key != keep:
                self._kept_bytes -= self._kept.pop(key)["bytes"]
        if self._kept_bytes > self._cache_bytes and keep in self._kept:
            self._kept_bytes -= self._kept.pop(keep)["bytes"]

    def RequestData(self, request, inInfo, outInfo):
        from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP


        if not self._files:
            raise RuntimeError("TackOctreeLazyReader: no file name")
        info = outInfo.GetInformationObject(0)
        step = 0
        if info.Has(SDDP.UPDATE_TIME_STEP()) and len(self._times) > 1:
            step = step_index(self._times, info.Get(SDDP.UPDATE_TIME_STEP()))
        output = vtkTackOctreeDataSet.GetData(outInfo)
        # The fields asked for that the file has: a name it does not have (an array a
        # filter downstream makes, say) is not this reader's to give. None asked: the
        # octree alone, its geometry (a surface drawn in one color still needs it;
        # nothing executes this reader for an output nobody shows).
        known = available_fields(info) or {}
        names = [n for n in requested_fields(info) if n in known]
        output.dataset = self._view_of(self._files[step], names)
        if len(self._times) > 1:
            output.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), self._times[step])
        return 1


class _OctreeFilter(VTKPythonAlgorithmBase):
    """An octree in, an octree out (``compute``)."""

    #: It takes part in field requests: passes them on and adds the fields it needs.
    takes_field_requests = True

    def __init__(self, **parameters):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=1,
                                        inputType="vtkTackOctreeDataSet", nOutputPorts=1,
                                        outputType="vtkTackOctreeDataSet")
        for name, value in parameters.items():
            setattr(self, name, value)

    def RequestDataObject(self, request, inInfo, outInfo):
        return _octree_output(outInfo)

    def RequestUpdateExtent(self, request, inInfo, outInfo):
        _request_own_fields(self, inInfo, outInfo)
        return 1

    def RequestData(self, request, inInfo, outInfo):
        source = vtkTackOctreeDataSet.GetData(inInfo[0])
        if _waits_for_a_field(self, inInfo):
            vtkTackOctreeDataSet.GetData(outInfo).dataset = None
            return 1
        if source is None or source.dataset is None:
            raise RuntimeError(f"{type(self).__name__}: the input holds no octree")
        vtkTackOctreeDataSet.GetData(outInfo).dataset = self.compute(source.dataset)
        return 1


def _request_own_fields(algorithm, inInfo, outInfo):
    """A filter's RequestUpdateExtent: where its input takes field requests, ask for
    what its output was asked for and the filter's own ``field``. A filter without a
    field asks for none (and gives nothing, ``_waits_for_a_field``): nothing is read or
    computed until one is chosen."""
    upstream = inInfo[0].GetInformationObject(0)
    if not takes_requests(upstream):
        return
    names = [algorithm.field] if getattr(algorithm, "field", None) else []
    add_fields(outInfo.GetInformationObject(0), upstream, names)


def _waits_for_a_field(algorithm, inInfo):
    """Whether ``algorithm`` computes with a ``field`` it has not been given, on an
    input that reads only the fields asked of it: then its output is empty (no field
    is chosen for it, the first or any other, which would be read)."""
    if not hasattr(type(algorithm), "field") or algorithm.field:
        return False
    return takes_requests(inInfo[0].GetInformationObject(0))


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

    FIELDS = ("field",)
    OPTIONAL_FIELDS = ("field",)
    FIELD_ATTRIBUTES = {"field": "cell"}
    PARAMETER_RANGES = {"lower": ("field", "field"), "upper": ("field", "field")}
    field = Parameter(None, "the cell field (none: the octree's first; on a reader that "
                             "reads on request, nothing computed until one is chosen)")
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

    FIELDS = ("field",)
    OPTIONAL_FIELDS = ("field",)
    FIELD_ATTRIBUTES = {"field": "cell"}
    PARAMETER_RANGES = {"lower": ("field", "field"), "upper": ("field", "field")}
    field = Parameter(None, "the cell field (none: the octree's first; on a reader that "
                             "reads on request, nothing computed until one is chosen)")
    lower = Parameter(0.0, "the least value of a clump")
    upper = Parameter(1.0, "the greatest value of a clump")

    def compute(self, octree):
        from tack.dataset.octree_clumps import clumps

        return clumps(octree, _field_of(octree, self.field), float(self.lower),
                      float(self.upper))


class _OctreeToSurface(VTKPythonAlgorithmBase):
    """An octree in, a surface out (``compute`` gives a Tack ``DataSet``), as a
    ``vtkUnstructuredGrid``."""

    #: It takes part in field requests: passes them on and adds the fields it needs.
    takes_field_requests = True

    def __init__(self, **parameters):
        VTKPythonAlgorithmBase.__init__(self, nInputPorts=1,
                                        inputType="vtkTackOctreeDataSet", nOutputPorts=1,
                                        outputType="vtkUnstructuredGrid")
        for name, value in parameters.items():
            setattr(self, name, value)

    def RequestUpdateExtent(self, request, inInfo, outInfo):
        _request_own_fields(self, inInfo, outInfo)
        return 1

    def RequestData(self, request, inInfo, outInfo):
        from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid

        from tack.interop.vtk import dataset_to_vtk

        source = vtkTackOctreeDataSet.GetData(inInfo[0])
        if _waits_for_a_field(self, inInfo):
            vtkUnstructuredGrid.GetData(outInfo).Initialize()
            return 1
        if source is None or source.dataset is None:
            raise RuntimeError(f"{type(self).__name__}: the input holds no octree")
        made = dataset_to_vtk(self.compute(source.dataset))
        vtkUnstructuredGrid.GetData(outInfo).ShallowCopy(made)
        return 1


class TackOctreeContour(_OctreeToSurface):
    """The surface where the cell field ``field`` is ``value``
    (``octree_contour.contour``: from the dual cells it crosses alone), its points
    carrying the octree's scalar fields, interpolated along the dual edges (in 3D):
    on a reader that reads on request, those asked for (the field to color by). The
    field's ranges are kept for the input, so another value costs only the
    surface."""

    FIELDS = ("field",)
    OPTIONAL_FIELDS = ("field",)
    FIELD_ATTRIBUTES = {"field": "cell"}
    PARAMETER_RANGES = {"value": ("field", "field")}
    field = Parameter(None, "the cell field (none: the octree's first; on a reader that "
                             "reads on request, nothing computed until one is chosen)")
    value = Parameter(0.5, "the value of the surface")

    def RequestInformation(self, request, inInfo, outInfo):
        # The fields go to the surface's points (interpolated): said downstream, so a
        # consumer asks for them as point fields.
        _tell_associations(outInfo.GetInformationObject(0), "point")
        return 1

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
    What the mapper does (moving pictures, ``progressive`` still frames) is
    ``volume_mapper``'s.

    The volume property's opacity unit distance is counted in the octree's finest
    cells (VTK's default, 1, is one).

    ``second_array`` (a field name, or None) adds a second field to the same march,
    classified by ``second_functions`` (a ``vtkColorTransferFunction`` and a
    ``vtkPiecewiseFunction``) and blended with the first by their opacities at
    each sample: two volumes that overlap, drawn as one (the Deep Water Impact
    tools' ``two_fields.TwoFields``, found beside ``amr_volume`` or at
    ``TACK_TWO_FIELDS``)."""
    from tack.dataset import octree_volume
    from tack.interop.vtk.volume_mapper import volume_mapper_class

    amr_volume = amr_volume or os.environ.get("TACK_AMR_VOLUME")
    if not amr_volume:
        raise RuntimeError("octree_volume_mapper: give amr_volume or set TACK_AMR_VOLUME "
                           "(the AMR volume work's tools: tack_march, tack_composite)")
    # ``chunk``: the corner values made 2 M nodes a launch, each waited for. In one
    # launch, 78 M nodes held the GPU 2 s in one command buffer, which macOS kills
    # ("Impacting Interactivity") when the display needs the GPU meanwhile.
    options = {"blend": 2, "macrocells": 256, "divide": 2, "balanced": 1, "chunk": 2_000_000,
               **renderer_options}

    class TackOctreeVolumeMapper(volume_mapper_class()):
        data_type = vtkTackOctreeDataSet
        #: What ``make_renderer`` takes besides the data, for the renderers kept with it.
        renderer_options = options

        def fields_of(self, dataset):
            return list(dataset.fields)

        def make_renderer(self, dataset, name, second):
            if second is None:
                return octree_volume.OctreeRenderer(dataset, name, amr_volume, **options)
            return _two_fields(amr_volume)(dataset, name, second, amr_volume,
                                           macrocells=options["macrocells"],
                                           chunk=options["chunk"])

    return TackOctreeVolumeMapper()


def _two_fields(amr_volume):
    import sys

    found = os.environ.get("TACK_TWO_FIELDS") or os.path.dirname(os.path.abspath(amr_volume))
    for path in (amr_volume, found):
        if path not in sys.path:
            sys.path.insert(0, path)
    from two_fields import TwoFields

    return TwoFields
