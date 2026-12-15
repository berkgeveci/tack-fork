# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Topology: cells, and the faces and edges derived from them.

Two kinds of topology, as in ``docs/vis-guide/design/dataset-api.md`` §3.1:

- ``UnstructuredTopology(types, offsets, connectivity)``: any mix of the
  linear shapes, stored as a ``vtkUnstructuredGrid`` stores them.
- ``StructuredTopology(point_dims)``: the cells of a structured grid,
  connectivity implied by the dimensions.

Both give their cells as *groups*, one per shape present, which a kernel
iterates one at a time (``tack.dataset.for_each``). Faces and edges are not
stored; ``faces()`` and ``edges()`` derive them from any topology by the
same kernels, through the groups' cell views: every (cell, local face) is
keyed by its sorted point ids, two stable sorts bring a face's copies
together, and each run of equal keys is one face. Its first copy is *side
0* -- the face's points are listed in that cell's outward order -- and a
second copy, if any, is side 1. Edges are runs of (low, high) point-id
pairs; each (cell, local edge) records whether it runs low to high.

Every id a topology stores or derives has its ``id_dtype`` (``tack.dataset.ids``):
``i32``, or ``i64`` for a topology too large for it or asked to use it.
"""

import math

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.algorithms.sort import argsort
from tack.arrays import Cast, ConstantArray, CountingArray, _Implicit, _metadata, size_of
from tack.dataset import ids, shapes
from tack.dataset.buckets import (
    _CHUNK,
    _largest_counts,
    bucket_order,
    key_order,
    run_offsets,
    sorted_key_order,
)
from tack.dataset.views import (
    _COLLAPSED_SIDE,
    DomainGroup,
    _Cells,
    _Edges,
    _Faces,
    _MixedPolyhedra,
    _OffsetCells,
    _PolygonFaces,
    _StructuredHexahedra,
    _StructuredLines,
    _StructuredQuads,
)
from tack.lang.array import Array
from tack.runtime.dispatch import as_device, backend_of, get_backend, on_inputs_device, same_device

__all__ = ["Edges", "Faces", "StructuredTopology", "UnstructuredTopology"]


def _as_field(values, dtype):
    if isinstance(values, (Array, _Implicit)):
        if values.dtype != dtype:
            raise TypeError(f"expected a {dtype.name} field, got {values.dtype.name}")
        return values
    values = np.ascontiguousarray(values)
    out = tack.empty(values.shape, dtype)
    if values.size:
        tack.copyto(out, values.astype(dtype.numpy_dtype))
    return out


def uniform_cells(shape_id, count, id_dtype, points_per_cell=None):
    """``(types, offsets)`` of ``count`` cells of one VTK type, each of
    ``points_per_cell`` points (the shape's own count by default), as implicit
    arrays: a ``ConstantArray`` and a ``CountingArray``, computed where they are
    read and stored nowhere -- VTK's constant and affine arrays, as a filter
    whose cells are all one shape (a contour's triangles, vertex cells) gives
    them."""
    k = points_per_cell or shapes.shape_class(shape_id).NUM_POINTS
    return (ConstantArray(shape_id, count, dtype=tack.u8),
            CountingArray(count + 1, start=0, step=k, dtype=id_dtype))


def _ids_of(values, id_dtype):
    """A topology's offsets or connectivity in ``id_dtype``: an implicit array kept
    implicit -- a counting or constant one remade in that type, so it stays what
    it is (and crosses to VTK as an affine or constant array), anything else
    cast -- and a stored one converted."""
    if isinstance(values, _Implicit):
        if values.dtype == id_dtype:
            return values
        if isinstance(values, CountingArray):
            return CountingArray(values.size, start=values.start, step=values.step,
                                 dtype=id_dtype)
        if isinstance(values, ConstantArray):
            return ConstantArray(int(values.value.numpy().reshape(-1)[0]), values.size,
                                 dtype=id_dtype, device=values.device)
        return Cast(values, id_dtype)
    return ids.as_ids(values, id_dtype, check=False)


# ── Cell groups ─────────────────────────────────────────────────────

@tack.kernel
def _histogram_types(types, keys, counts):
    for c in range(keys.shape[0]):              # types may be implicit: no shape
        t = tack.i32(types[c])
        keys[c] = t
        tack.atomic_add(counts, t, 1)


# On the CPU the types are counted by chunks, each into a private table, and the
# tables summed: no atomics. With one atomic counter per type, a mesh of one
# type put every worker on one counter: 34 ms for 1M cells against 2.7 ms on
# one thread, nearly all of a fresh topology's cost. At most _TYPE_CHUNKS
# chunks, so the tables stay small.
_TYPE_CHUNK = 4096
_TYPE_CHUNKS = 1024


@tack.kernel
def _count_types(types, keys, chunk_counts, n, chunk, nchunks):
    # chunk_counts[t * nchunks + c]: the cells of type t in chunk c.
    for c in range(nchunks):
        table = tack.local_array(tack.i32, 256)
        for t in range(256):
            table[t] = 0
        start = c * chunk
        end = min(start + chunk, n)
        for i in range(start, end):
            t = tack.i32(types[i])
            keys[i] = t
            table[t] = table[t] + 1
        for t in range(256):
            chunk_counts[t * nchunks + c] = table[t]


@tack.kernel
def _sum_type_counts(chunk_counts, counts, nchunks):
    for t in range(256):
        total = 0
        for c in range(nchunks):
            total += chunk_counts[t * nchunks + c]
        counts[t] = total


def _type_counts(types, n):
    """Each cell's type as an i32 key, and the count of each of the 256 types."""
    keys = tack.empty((n,), tack.i32)
    counts = tack.zeros((256,), tack.i32)
    if get_backend().supports_workgroups:
        # GPUs run the chunk tables as few threads with spilled tables; their
        # atomics stay.
        _histogram_types(types, keys, counts)
        return keys, counts
    chunk = max(_TYPE_CHUNK, -(-n // _TYPE_CHUNKS))
    nchunks = -(-n // chunk)
    chunk_counts = tack.empty((256 * nchunks,), tack.i32)
    _count_types(types, keys, chunk_counts, n, chunk, nchunks)
    _sum_type_counts(chunk_counts, counts, nchunks)
    return keys, counts


@tack.kernel
def _gather_shape(order, start, offsets, connectivity, ids, rows, bad):
    for c in range(rows.shape[0]):
        cell = order[start + c]
        ids[c] = cell
        begin = offsets[cell]
        count = offsets[cell + 1] - begin
        if count != rows.shape[1]:
            tack.atomic_add(bad, 0, 1)
        for j in range(rows.shape[1]):
            rows[c, j] = connectivity[begin + min(j, count - 1)] if count > 0 else 0


@tack.kernel
def _ids_from(order, start, ids):
    for c in range(ids.shape[0]):
        ids[c] = order[start + c]


@tack.kernel
def _corner_keys(cells, start, keys):
    for c in cells:
        first = start + cells.index(c) * cells.NUM_POINTS
        for j in range(cells.NUM_POINTS):
            keys[first + j] = cells.point_id(c, j)


@tack.kernel
def _polyhedral_corner_keys(cells, start, corners, keys):
    for c in cells:
        first = start + corners[cells.index(c)]
        for j in range(cells.num_points(c)):
            keys[first + j] = cells.point_id(c, j)


@tack.kernel
def _polygon_edge_counts(types, offsets, counts):
    for c in range(counts.shape[0]):
        counts[c] = offsets[c + 1] - offsets[c] if types[c] == shapes.POLYGON else 0


@tack.kernel
def _polygon_edge_keys(types, offsets, connectivity, starts, keys, firsts, n_cells):
    # Each polygon's edge k, from its point k to the next round its loop: its key
    # (low, high) and the point it starts from.
    for c in range(n_cells):
        if types[c] == shapes.POLYGON:
            begin = offsets[c]
            n = offsets[c + 1] - begin
            for k in range(n):
                p = connectivity[begin + k]
                q = connectivity[begin + (k + 1 if k + 1 < n else 0)]
                keys[starts[c] + k] = [min(p, q), max(p, q)]
                firsts[starts[c] + k] = p


@tack.kernel
def _polygon_edges_from_runs(order, runs, keys, firsts, face_points, cell_faces,
                             cell_face_sides, problems, count):
    # Each run of equal keys one edge, stored as its first polygon walks it (side
    # 0); a second polygon walking it the other way is its side 1. problems: [0]
    # an edge of three or more polygons, [1] two polygons walking it the same way.
    for r in range(count):
        begin = runs[r]
        end = runs[r + 1]
        first = order[begin]
        a = firsts[first]
        key = keys[first]
        face_points[2 * r] = a
        face_points[2 * r + 1] = key[1] if key[0] == a else key[0]
        if end - begin > 2:
            tack.atomic_add(problems, 0, 1)
        for i in range(begin, end):
            e = order[i]
            cell_faces[e] = r
            cell_face_sides[e] = tack.u8(0 if i == begin else 1)
            if i > begin and firsts[e] == a and key[0] != key[1]:
                tack.atomic_add(problems, 1, 1)


@tack.kernel
def _every_other(out):
    for i in range(out.shape[0]):
        out[i] = 2 * i


@tack.kernel
def _point_counts(cells, counts):
    for c in cells:
        counts[cells.index(c)] = cells.num_points(c)


def corner_layout(topology):
    """Where each group's (cell, corner) entries start in the layout of all of them,
    group by group, a cell's corners together (``index(c)`` within the group). A
    shape group's cell ``c`` has its ``NUM_POINTS`` from ``start + index(c) *
    NUM_POINTS``; the polyhedra of a mixed topology have their connectivity's
    points from ``start + corners[index(c)]``, ``corners`` from
    `polyhedral_corners`."""
    groups = topology.groups()
    starts = np.concatenate([[0], np.cumsum([
        g.count * g.shape.NUM_POINTS if g.shape.REFERENCE else polyhedral_corners(topology)[1]
        for g in groups])]).astype(int)
    return {g: int(s) for g, s in zip(groups, starts[:-1])}, int(starts[-1])


@on_inputs_device
def polyhedral_corners(topology):
    """Where each polyhedron of a mixed topology has its (cell, corner) entries in
    its group's part of `corner_layout`, by its position in the group: ``(offsets,
    total)``, ``offsets`` CSR (one more than the group's cells) in ``id_dtype``.
    Derived on first use and kept."""
    if topology._polyhedral_corners is None:
        group = next(g for g in topology.groups() if not g.shape.REFERENCE)
        offsets = tack.empty((group.count + 1,), topology.id_dtype)
        counts = tack.empty((group.count,), topology.id_dtype)
        if group.count:
            _point_counts(group.view(), counts)
        total = exclusive_scan(counts, offsets, group.count, close=True)
        topology._polyhedral_corners = (offsets, int(total))
    return topology._polyhedral_corners


def corner_keys(topology, start_of, total):
    """Each (cell, corner) entry's point id, in `corner_layout`'s order."""
    keys = tack.empty((total,), topology.id_dtype)
    for group in topology.groups():
        if not group.count:
            continue
        if group.shape.REFERENCE:
            _corner_keys(group.view(), start_of[group], keys)
        else:
            _polyhedral_corner_keys(group.view(), start_of[group],
                                    polyhedral_corners(topology)[0], keys)
    return keys


class _OnItsArrays:
    """For an object whose device is that of the arrays it holds (derived faces
    and edges): ``_device``, what `on_inputs_device` reads, so its methods run
    there."""

    @property
    def _device(self):
        return same_device(type(self).__name__, vars(self).values())


@tack.kernel
def _range_problems(offsets, total, problems, n):
    # Ranges [offsets[c], offsets[c + 1]) that run backwards or leave [0, total]
    # (problems[0]), and offsets that do not start at 0 and end at total ([2]).
    for c in range(n):
        a = offsets[c]
        b = offsets[c + 1]
        if a > b or a < 0 or b > total:
            tack.atomic_add(problems, 0, 1)
        if (c == 0 and a != 0) or (c == n - 1 and b != total):
            tack.atomic_add(problems, 2, 1)


@tack.kernel
def _id_problems(members, limit, problems, n):
    # Entries outside [0, limit) (problems[1]); members may be implicit: no shape.
    for k in range(n):
        m = members[k]
        if m < 0 or m >= limit:
            tack.atomic_add(problems, 1, 1)


def _csr_problems(offsets, members, limit, offsets_name, members_name, limit_name):
    """What is wrong with a CSR pair whose members are ids below ``limit``: a list of
    sentences, empty when nothing is. Reads back three integers."""
    n = size_of(offsets) - 1
    total = size_of(members)
    problems = tack.zeros((3,), tack.i32)
    if n > 0:
        _range_problems(offsets, total, problems, n)
    if total:
        _id_problems(members, limit, problems, total)
    p = problems.numpy()
    found = []
    if p[2] or (n == 0 and total):
        found.append(f"{offsets_name} does not start at 0 and end at {total}, the length of "
                     f"{members_name}")
    if p[0]:
        found.append(f"{p[0]} of the {n} ranges in {offsets_name} run backwards or leave "
                     f"[0, {total}]")
    if p[1]:
        found.append(f"{p[1]} of the {total} entries of {members_name} are outside "
                     f"[0, {limit}) ({limit_name})")
    return found


def _refuse(kind, found):
    if found:
        raise ValueError(f"invalid {kind}: " + "; ".join(found))


def _checks_ids():
    """Whether topologies check their ids when made: in debug mode
    (`tack.set_debug`, ``TACK_DEBUG``), where a bad id would otherwise be read
    or written out of bounds by the first derivation that follows it."""
    from tack.runtime.dispatch import debug_enabled

    return debug_enabled()


@tack.kernel
def _polyhedra_problems(types, offsets, connectivity, cell_face_offsets, cell_faces,
                        face_offsets, face_points, problems, n):
    # problems: [0] faces on a cell that is not a polyhedron, [1] a polyhedron of
    # fewer than four faces, [2] a face point not in the cell's connectivity, [3]
    # a connectivity point on none of the cell's faces or listed twice.
    for c in range(n):
        first = cell_face_offsets[c]
        last = cell_face_offsets[c + 1]
        if tack.i32(types[c]) != shapes.POLYHEDRON:
            if last > first:
                tack.atomic_add(problems, 0, 1)
        else:
            if last - first < 4:
                tack.atomic_add(problems, 1, 1)
            begin = offsets[c]
            end = offsets[c + 1]
            missing = 0
            for e in range(first, last):
                f = cell_faces[e]
                for k in range(face_offsets[f], face_offsets[f + 1]):
                    p = face_points[k]
                    found = 0
                    for j in range(begin, end):
                        if connectivity[j] == p:
                            found = 1
                    if found == 0:
                        missing = 1
            if missing == 1:
                tack.atomic_add(problems, 2, 1)
            stray = 0
            for j in range(begin, end):
                p = connectivity[j]
                for i in range(begin, j):
                    if connectivity[i] == p:
                        stray = 1
                on = 0
                for e in range(first, last):
                    f = cell_faces[e]
                    for k in range(face_offsets[f], face_offsets[f + 1]):
                        if face_points[k] == p:
                            on = 1
                if on == 0:
                    stray = 1
            if stray == 1:
                tack.atomic_add(problems, 3, 1)


def lines_only(topology):
    """Whether ``topology`` is unstructured or structured with lines its
    highest-dimensional cells, whose ``faces()`` (points) are not derived."""
    return isinstance(topology, _Topology) and topology.dimension == 1


class _Topology:
    """What both kinds share: the derived faces and edges, made once and kept.

    A topology is on the device its arrays are on (``device``); everything
    derived from it is made there, its entry points running under that device
    (`on_inputs_device`), and its algorithms run there too.
    """

    _faces = None
    _edges = None
    _point_links = None
    #: Where a mixed topology's polyhedra have their corners (`polyhedral_corners`).
    _polyhedral_corners = None
    #: Whether polyhedra stand beside shaped cells (`UnstructuredTopology`'s).
    has_polyhedra = False
    #: Whether polygons stand beside shaped cells (`UnstructuredTopology`'s; known
    #: once its groups are).
    has_polygons = False

    @property
    def mixed(self):
        """Whether cells without a reference element -- polyhedra or polygons --
        stand beside shaped cells: what an algorithm goes group by group for."""
        return self.has_polyhedra

    def __repr__(self):
        return f"{type(self).__name__}({self.num_cells} cells, {self.num_points} points)"

    def __str__(self):
        from tack.dataset._describe import describe

        return describe(self)
    #: The last `CellLocator` made for this topology's cells without one given
    #: (`locator.cached_locator`), for whatever geometry it was made from.
    _locator = None
    #: The `PointLocator` it keeps (`point_locator.cached_point_locator`).
    _point_locator = None
    #: The boundary `extract_surface` found, from the cells alone
    #: (`extract_surface._fresh_boundary`) or from the derived faces: the
    #: surface's topology and the maps that carry fields onto it, so that a
    #: repeated call only carries the fields; and the surface's geometry with the
    #: geometry it was taken from (`_on_boundary`).
    _boundary = None
    #: Its 2D cells' sides matched by their points, for contour lines
    #: (`contour._sides`): a side of any number of cells, unlike `faces()`.
    _sides = None

    #: The arrays it is built from, which say its device.
    _STORED = ()

    def validate(self):
        """Check the arrays it is built from, on their device, reading back a few
        integers: offsets start at 0, never run backwards and end at their
        members' length; every id is within its range (points, faces); the
        cells' types and point counts agree. Raises ``ValueError`` saying what
        is wrong and how often; returns the topology. Debug mode
        (`tack.set_debug`) checks the ids of every topology when it is made.
        A structured topology holds no arrays and has nothing to check."""
        return self

    @property
    def _device(self):
        found = self.__dict__.get("_found_device")
        if found is None:
            found = same_device(type(self).__name__,
                                [getattr(self, name, None) for name in self._STORED])
            if found is not None:           # its arrays never change: keep it
                self.__dict__["_found_device"] = found
        return found

    @property
    def device(self):
        """The `tack.Device` its arrays are on, where it and its datasets compute."""
        return as_device(self._device or get_backend())

    def to_device(self, device):
        """This topology on ``device``: itself if it is already there, else one
        made from its arrays copied there (what it derives is derived afresh)."""
        target = as_device(backend_of(device))
        if target._backend.memory_domain == self.device._backend.memory_domain:
            return self
        return self._moved(target)

    def _moved(self, target):
        """A copy on ``target`` (a `tack.Device`), from its arrays copied there."""
        raise NotImplementedError

    @on_inputs_device
    def point_links(self):
        """Each point's cell corners, derived on first use and kept: ``(offsets,
        entries)``, CSR by point in ``id_dtype``, ``entries`` indexing the (cell,
        corner) layout of ``corner_layout`` in increasing order. Bucketed by point,
        as VTK builds its cell links, rather than sorted."""
        if self._point_links is None:
            start_of, total = corner_layout(self)
            groups = [g for g in self.groups() if g.count]
            connectivity = getattr(self, "connectivity", None)
            if (len(groups) == 1 and isinstance(connectivity, Array)
                    and connectivity.dtype is self.id_dtype and size_of(connectivity) == total):
                # One shape, its points in cell order: the layout is the
                # connectivity, and its point ids are the keys as they stand.
                keys = connectivity
            else:
                keys = corner_keys(self, start_of, total)
            order, offsets = bucket_order(keys, self.num_points, self.id_dtype)
            self._point_links = (offsets, order)
        return self._point_links

    @property
    def dimension(self):
        """The cells' highest dimension: 3 for a mesh with solids, 2 for a surface."""
        return max((g.shape.DIMENSION for g in self.groups() if g.count), default=0)

    @on_inputs_device
    def faces(self):
        """The faces (``Faces``): codimension 1 of the cells of the highest
        dimension -- polygons of a 3D mesh, edges of a 2D one. Derived on first
        use and kept."""
        if self._faces is None:
            if lines_only(self):
                # Lines declare no faces (a line's would be its end points),
                # and deriving none made a line mesh's boundary empty.
                raise NotImplementedError(
                    "the faces of a mesh of lines (a 1D grid's, say) are not derived: "
                    "their faces would be points. A PolylineTopology's are its chains' ends")
            self._faces = Faces._derive(self)
        return self._faces

    @on_inputs_device
    def edges(self):
        """The edges of every cell (``Edges``), derived on first use and kept."""
        if self._edges is None:
            self._edges = Edges._derive(self)
        return self._edges

    def groups(self):
        """The cells as one ``DomainGroup`` per shape present, with their start in a
        per-group layout (``start``: the count of cells in earlier groups)."""
        raise NotImplementedError


@tack.device_class
class _Shifted(_Implicit):
    """``base[k] + shift``: ids offset from another array's, read in place: a piece set's
    pieces' ids from the set's (``_piece_set``), and the set's from its pieces'."""

    def __init__(self, base, shift):
        self.base = arrays._operand(base)
        self.shift = int(shift)
        _metadata(self, arrays.size_of(self.base), None, arrays.dtype_of(self.base))

    @tack.func
    def get(self, k):
        return self.base.get(k) + self.shift


def _offset_stretch(connectivity, size):
    """``(stretch, offset)`` where ``connectivity`` is ``size`` ids of a stored array
    from some start, plus an offset (``_Shifted`` over a ``View`` of it): the stored
    stretch, a view, and the offset. None for anything else."""
    from tack.arrays import View, _Explicit

    if not isinstance(connectivity, _Shifted) or not isinstance(connectivity.base, View):
        return None
    view = connectivity.base
    if not isinstance(view.base, _Explicit) or type(view.base.values) is not Array:
        return None
    values = view.base.values
    if values.ndim != 1 or view.size != size:
        return None
    return values[view.start:view.start + size], connectivity.shift


class UnstructuredTopology(_Topology):
    """Holds cells of any of the linear shapes, with polyhedra and polygons beside them.

    Each cell has a VTK type and its point ids at
    ``connectivity[offsets[c]:offsets[c + 1]]``. Ids are kept in
    ``id_dtype``: ``i32`` unless asked for ``tack.i64``, given ``i64`` fields,
    or too large for ``i32`` -- a mesh whose ids, connectivity or derived
    arrays (twelve edges a cell) pass ``2**31 - 1``. Any of the three arrays
    may be an implicit array (``tack.arrays``), kept as it is: the types of
    cells all of one shape a ``ConstantArray``, the offsets of cells all of
    one size a ``CountingArray`` (``uniform_cells`` makes both), the
    connectivity of cells that each have their own points a
    ``CountingArray`` too. VTK's constant and affine arrays map onto them.

    Parameters
    ----------
    types : Field, tack.Array or implicit array
        A VTK type per cell, kept as ``u8``.
    offsets : Field, tack.Array or implicit array
        Where each cell's ids start in ``connectivity``, and one more entry.
    connectivity : Field, tack.Array or implicit array
        The cells' point ids.
    num_points : int, optional
        Number of points; by default one past the highest id used, but a
        dataset may have points no cell uses, as VTK's may.
    id_dtype : tack.ScalarType, optional
        ``tack.i32`` or ``tack.i64``; by default as above.
    polyhedra : tuple of tack.Array, optional
        The faces of polyhedra (type 42, ``shapes.POLYHEDRON``):
        ``(face_offsets, face_points, cell_face_offsets, cell_faces,
        cell_face_sides)``, laid out as a ``PolyhedralTopology``'s, each face
        stored once with its points in the order that winds it out of its side
        0. ``cell_face_offsets`` has an entry per cell and one more, a shaped
        cell's range empty, so a polyhedron's faces are
        ``cell_faces[cell_face_offsets[c]:cell_face_offsets[c + 1]]``;
        ``cell_face_sides`` says per entry whether the face is wound out of
        the cell (0) or into it (1). A polyhedron's connectivity is its
        distinct points, as VTK's is. A face a polyhedron shares with a shaped
        cell is stored once, and ``faces()`` makes the shaped cell its other
        side.

    Raises
    ------
    TypeError
        If an array is not a field or array of ids.
    ValueError
        If ``offsets`` has not one entry per cell and one more, the
        polyhedra's arrays are not laid out as above, or (in debug mode) the
        ids are out of order or out of range.
    """

    @classmethod
    def from_cell_blocks(cls, blocks, num_points):
        """Makes a topology of cells in blocks of one shape each, held as they are.

        Cells are numbered block after block, as solvers and VTK's cell grids keep
        them. Each block is one shape group whose rows are the block's own array,
        so nothing is gathered or copied (a mixed ``types``/``offsets``/
        ``connectivity`` is sorted by shape and gathered into rows); ``types``,
        ``offsets`` and ``connectivity`` are implicit over the blocks, VTK's flat
        arrays computed where they are read.

        Parameters
        ----------
        blocks : list of tuple
            ``(shape, rows)`` per block: a shape class or VTK type, and its
            cells' point ids, an i32 or i64 array of ``(cells, corners)`` or
            flat, every block's of one type. A host array is copied once.
        num_points : int
            Number of points.

        Returns
        -------
        UnstructuredTopology
            The topology; its ``cell_blocks`` lists the blocks as ``(shape,
            first cell, count)``.

        Raises
        ------
        ValueError
            If there are no blocks, or a block's ids are not a whole number of
            its cells.
        TypeError
            If a block's ids are not i32 or i64, or the blocks' differ in type.
        """
        from tack.arrays import Concatenate

        if not blocks:
            raise ValueError("from_cell_blocks takes one or more blocks")
        parsed = []
        id_dtype = None
        for shape, rows in blocks:
            shape = shape if isinstance(shape, type) else shapes.shape_class(int(shape))
            k = shape.NUM_POINTS
            if not isinstance(rows, Array):
                host = np.ascontiguousarray(rows)
                if host.dtype not in (np.int32, np.int64):
                    host = host.astype(np.int64)
                rows = tack.array(host.reshape(-1))          # a host array is copied once
            if rows.dtype not in (tack.i32, tack.i64):
                raise TypeError(f"a block's point ids are i32 or i64, not {rows.dtype.name}")
            if id_dtype is not None and rows.dtype != id_dtype:
                raise TypeError("every block's point ids are of one type")
            id_dtype = rows.dtype
            if size_of(rows) % k:
                raise ValueError(f"a block of {shape.__name__} cells holds a multiple of "
                                 f"{k} point ids, not {size_of(rows)}")
            parsed.append((shape, rows.reshape((size_of(rows) // k, k)), size_of(rows) // k))
        types, offsets, connectivity, groups = [], [], [], []
        start = corner = 0
        for shape, rows, count in parsed:
            k = shape.NUM_POINTS
            types.append(ConstantArray(int(shape.ID), count, dtype=tack.u8))
            offsets.append(CountingArray(count, start=corner, step=k, dtype=id_dtype))
            connectivity.append(rows.reshape((count * k,)))
            groups.append(DomainGroup(
                _Cells, shape, (rows, CountingArray(count, start=start, dtype=id_dtype), count),
                count, start))
            start += count
            corner += count * k
        offsets.append(ConstantArray(corner, 1, dtype=id_dtype))
        topology = cls(Concatenate(*types), Concatenate(*offsets), Concatenate(*connectivity),
                       num_points=num_points, id_dtype=id_dtype)
        topology._known(sorted({int(shape.ID) for shape, _, _ in parsed}))
        topology._groups = [g for g in groups if g.count] or groups[:1]
        topology.cell_blocks = [(shape, g.start, g.count) for (shape, _, _), g in zip(parsed, groups)]
        return topology

    _STORED = ("types", "offsets", "connectivity")
    #: The polyhedra's arrays, when it has any (``polyhedra``).
    _POLYHEDRAL = ("face_offsets", "face_points", "cell_face_offsets", "cell_faces",
                   "cell_face_sides")

    @property
    def mixed(self):
        """Tells whether polyhedra or polygons stand beside the shapes.

        Polygons are found by grouping the cells.
        """
        if self.has_polyhedra:
            return True
        self.groups()
        return self.has_polygons

    @property
    def reference_cells(self):
        """Tells whether every cell has a reference element.

        Not where polyhedra or polygons stand beside the shapes. Spaces that need
        one everywhere (``H1`` above order 1, ``L2``) read it; an algorithm
        chooses its path per group by ``group.shape.REFERENCE``.
        """
        return not self.mixed

    @on_inputs_device
    def __init__(self, types, offsets, connectivity, num_points=None, id_dtype=None,
                 polyhedra=None):
        self.types = _as_field(types, tack.u8)
        self.num_cells = size_of(self.types)
        offsets, connectivity = (v if isinstance(v, _Implicit) else ids.host_or_field(v)
                                 for v in (offsets, connectivity))
        if size_of(offsets) != self.num_cells + 1:
            raise ValueError(f"offsets must have num_cells + 1 = {self.num_cells + 1} "
                             f"entries, not {size_of(offsets)}")
        if num_points is None:
            used = (connectivity.numpy() if isinstance(connectivity, (Array, _Implicit))
                    else connectivity)
            num_points = int(used.max()) + 1 if used.size else 0
        self.num_points = int(num_points)
        extent = max(self.num_points, size_of(connectivity), 12 * self.num_cells)
        faces = None
        if polyhedra is not None:
            if len(polyhedra) != 5:
                raise ValueError("polyhedra are (face_offsets, face_points, cell_face_offsets, "
                                 "cell_faces, cell_face_sides)")
            faces = [v if isinstance(v, _Implicit) else ids.host_or_field(v)
                     for v in polyhedra[:4]]
            # Cell points and directed edges hold each face's points once a side.
            extent = max(extent, 2 * size_of(faces[1]), 2 * size_of(faces[0]),
                         size_of(faces[3]))
        if id_dtype is None and any(isinstance(v, _Implicit) and v.dtype == tack.i64
                                    for v in (offsets, connectivity)):
            id_dtype = tack.i64
        given = [v for v in (offsets, connectivity, *(faces or ())) if isinstance(v, Array)]
        self.id_dtype = ids.choose(id_dtype, extent, given=given)
        self.offsets = _ids_of(offsets, self.id_dtype)
        self.connectivity = _ids_of(connectivity, self.id_dtype)
        if faces is not None:
            (self.face_offsets, self.face_points, self.cell_face_offsets,
             self.cell_faces) = (_ids_of(v, self.id_dtype) for v in faces)
            self.cell_face_sides = _as_field(polyhedra[4], tack.u8)
            self.num_polyhedral_faces = size_of(self.face_offsets) - 1
            if size_of(self.cell_face_offsets) != self.num_cells + 1:
                raise ValueError(f"cell_face_offsets needs an entry per cell and one more, "
                                 f"{self.num_cells + 1}, not {size_of(self.cell_face_offsets)}")
            if size_of(self.cell_face_sides) != size_of(self.cell_faces):
                raise ValueError("cell_face_sides needs one entry per cell_faces entry")
            if self.num_polyhedral_faces < 0:
                raise ValueError("face_offsets has one entry more than there are faces")
            self.has_polyhedra = True
            self._STORED = UnstructuredTopology._STORED + self._POLYHEDRAL
        self._groups = None
        if _checks_ids():
            _refuse("unstructured topology", self._id_problems())

    def _id_problems(self):
        found = _csr_problems(self.offsets, self.connectivity, self.num_points, "offsets",
                              "connectivity", "num_points")
        if self.has_polyhedra:
            found += _csr_problems(self.face_offsets, self.face_points, self.num_points,
                                   "face_offsets", "face_points", "num_points")
            found += _csr_problems(self.cell_face_offsets, self.cell_faces,
                                   self.num_polyhedral_faces, "cell_face_offsets",
                                   "cell_faces", "the number of polyhedral faces")
            n = size_of(self.cell_face_sides)
            if n:
                problems = tack.zeros((3,), tack.i32)
                _id_problems(self.cell_face_sides, 2, problems, n)
                if problems[1]:
                    found.append(f"{problems[1]} of the {n} entries of cell_face_sides are "
                                 "neither 0 nor 1")
        return found

    def validate(self):
        """Checks the topology's ids, types and polyhedra.

        Checks what every topology's ``validate`` checks, and with polyhedra:
        only polyhedra have faces, each at least four, and a polyhedron's
        connectivity is exactly its faces' points.

        Returns
        -------
        UnstructuredTopology
            This topology.

        Raises
        ------
        ValueError
            If a check fails, naming each problem.
        """
        _refuse("unstructured topology", self._id_problems())
        self._groups = None
        self.groups()                    # the types are shapes, of their point counts
        if self.has_polyhedra:
            _refuse("unstructured topology", self._polyhedral_problems())
        return self

    def _polyhedral_problems(self):
        """What is wrong with the polyhedra beyond their ids: faces on cells that are
        not polyhedra, polyhedra of fewer than four faces, and connectivity that is
        not the cell's faces' points (a point missing from it or more than once in
        it, or one no face has)."""
        problems = tack.zeros((4,), tack.i32)
        if self.num_cells:
            _polyhedra_problems(self.types, self.offsets, self.connectivity,
                                self.cell_face_offsets, self.cell_faces, self.face_offsets,
                                self.face_points, problems, self.num_cells)
        p = problems.numpy()
        found = []
        if p[0]:
            found.append(f"{p[0]} cells that are not polyhedra have faces")
        if p[1]:
            found.append(f"{p[1]} polyhedra have fewer than four faces")
        if p[2]:
            found.append(f"{p[2]} polyhedra have face points missing from their "
                         "connectivity")
        if p[3]:
            found.append(f"{p[3]} polyhedra have connectivity points that are on none of "
                         "their faces, or there twice")
        from tack.dataset.polyhedra import unlisted_faces

        return found + unlisted_faces(self.cell_faces, self.num_polyhedral_faces)

    def _moved(self, target):
        polyhedra = None
        if self.has_polyhedra:
            polyhedra = tuple(getattr(self, name).to_device(target) for name in self._POLYHEDRAL)
        return UnstructuredTopology(self.types.to_device(target),
                                    self.offsets.to_device(target),
                                    self.connectivity.to_device(target),
                                    num_points=self.num_points, id_dtype=self.id_dtype,
                                    polyhedra=polyhedra)

    _cell_points = None

    @on_inputs_device
    def cell_points(self):
        """Gives each cell's points, sorted and unique, derived on first use and kept.

        A cell naming a point more than once has it once.

        Returns
        -------
        tuple of tack.Array
            ``(offsets, point_ids)``, CSR in ``id_dtype``, as a polyhedral or
            polyline topology gives them.
        """
        if self._cell_points is None:
            from tack.dataset.polyhedra import _counting, _derive_cell_points

            # Each cell as its one "face": its run of the connectivity.
            identity = tack.empty((self.num_cells + 1,), self.id_dtype)
            _counting(identity)
            self._cell_points = _derive_cell_points(self, identity, identity, self.offsets,
                                                    self.connectivity)
        return self._cell_points

    @on_inputs_device
    def groups(self):
        if self._groups is not None:
            return self._groups
        n = self.num_cells
        groups = []
        bad = tack.zeros((1,), tack.i32)
        if n and isinstance(self.types, ConstantArray):
            # One shape: no histogram of the types and no sort; the cells in order.
            t = int(self.types.value.numpy().reshape(-1)[0])
            self._known([t])
            groups.append(self._gathered(t, CountingArray(n, dtype=self.id_dtype), 0, n, bad))
        elif n:
            keys, counts = _type_counts(self.types, n)
            counts = counts.numpy()
            present = np.flatnonzero(counts)
            self._known([int(t) for t in present])
            order = argsort(keys, index_dtype=self.id_dtype)
            starts = np.concatenate([[0], np.cumsum(counts)])
            for t in present:
                groups.append(self._gathered(int(t), order, int(starts[t]), int(counts[t]),
                                             bad))
        if bad[0]:
            raise ValueError(f"{bad[0]} cells have a point count that does not "
                             "match their type")
        self._groups = groups
        return groups

    def _known(self, present):
        """Refuse cell types that are neither linear shapes, polygons nor, given their
        faces, polyhedra; derive the polygons' edges when there are polygons."""
        polyhedral, polygon = int(shapes.POLYHEDRON), int(shapes.POLYGON)
        unknown = [t for t in present if t not in shapes._BY_ID and t not in (polyhedral,
                                                                               polygon)]
        if unknown:
            raise ValueError(f"cell types {unknown} are not linear shapes, polygons or "
                             "polyhedra")
        if polyhedral in present and not self.has_polyhedra:
            raise ValueError("polyhedra (type 42) need their faces: pass polyhedra=(face_offsets, "
                             "face_points, cell_face_offsets, cell_faces, cell_face_sides)")
        if polygon in present:
            if self.has_polyhedra:
                raise NotImplementedError("polygons beside polyhedra in one topology")
            self._polygon_edges()

    def _polygon_edges(self):
        """The polygons' edges, laid out as polyhedra's faces are: each edge once
        (``face_offsets``/``face_points``, two points, as the first polygon walking
        it goes), each polygon's in its loop's order (``cell_face_offsets`` per
        cell, a shape's range empty, ``cell_faces``, ``cell_face_sides``: 0 for the
        first polygon, 1 for a second walking it the other way). Edges are shared
        among polygons only; a shape's edge takes the free side of a polygon's in
        ``faces()``, as a shape's face takes a polyhedron's."""
        n, idt = self.num_cells, self.id_dtype
        counts = tack.empty((n,), idt)
        _polygon_edge_counts(self.types, self.offsets, counts)
        starts = tack.empty((n + 1,), idt)
        total = exclusive_scan(counts, starts, n, close=True)
        keys = tack.empty((total,), tack.vec(2, idt))
        firsts = tack.empty((total,), idt)
        _polygon_edge_keys(self.types, self.offsets, self.connectivity, starts, keys, firsts, n)
        order = key_order(keys, self.num_points, idt)
        runs, count = run_offsets(keys, order)
        face_points = tack.empty((2 * count,), idt)
        cell_faces = tack.empty((total,), idt)
        cell_face_sides = tack.empty((total,), tack.u8)
        problems = tack.zeros((2,), tack.i32)
        if count:
            _polygon_edges_from_runs(order, runs, keys, firsts, face_points, cell_faces,
                                     cell_face_sides, problems, count)
        if problems[0]:
            raise ValueError(f"{problems[0]} edges are shared by more than two polygons")
        if problems[1]:
            raise ValueError(f"{problems[1]} edges are walked the same way by both their "
                             "polygons: neighbouring polygons wound opposite ways")
        face_offsets = tack.empty((count + 1,), idt)
        _every_other(face_offsets)
        (self.face_offsets, self.face_points, self.cell_face_offsets, self.cell_faces,
         self.cell_face_sides) = face_offsets, face_points, starts, cell_faces, cell_face_sides
        self.num_polyhedral_faces = count
        self.has_polygons = True

    def _gathered(self, t, order, start, count, bad):
        """The group of the ``count`` cells of type ``t``, ``order[start:start +
        count]``: their ids, and their point ids gathered into rows; for polyhedra,
        their ids, which their views read the topology's arrays by."""
        if t in (int(shapes.POLYHEDRON), int(shapes.POLYGON)):
            cell_ids = tack.empty((count,), self.id_dtype)
            if count:
                _ids_from(order, start, cell_ids)
            return DomainGroup(_MixedPolyhedra, shapes.Polyhedron if t == int(
                shapes.POLYHEDRON) else shapes.Polygon,
                               (self.cell_face_offsets, self.cell_faces, self.cell_face_sides,
                                self.face_offsets, self.face_points, self.offsets,
                                self.connectivity, cell_ids, count), count, start)
        shape = shapes.shape_class(t)
        k = shape.NUM_POINTS
        if (isinstance(order, CountingArray) and start == 0 and count == self.num_cells
                and isinstance(self.offsets, CountingArray) and self.offsets.start == 0
                and self.offsets.step == k):
            if type(self.connectivity) is Array:
                # One shape, the cells in order, each k points from k * c: the stored
                # connectivity is the rows, shared rather than gathered (an imported
                # mesh's -- VTK's, warp-simdata's -- stays one copy through the filters).
                rows = self.connectivity.reshape((count, k))
                cell_ids = tack.arange(count, dtype=self.id_dtype)
                return DomainGroup(_Cells, shape, (rows, cell_ids, count), count, start)
            stored = _offset_stretch(self.connectivity, count * k)
            if stored is not None:
                # A stretch of a stored array, offset: a piece of a piece set's views.
                # Its rows are the stretch, read with the offset (``_OffsetCells``).
                stretch, offset = stored
                cell_ids = tack.arange(count, dtype=self.id_dtype)
                return DomainGroup(_OffsetCells, shape,
                                   (stretch.reshape((count, k)), cell_ids, count, offset),
                                   count, start)
        cell_ids = tack.empty((count,), self.id_dtype)
        rows = tack.empty((count, k), self.id_dtype)
        _gather_shape(order, start, self.offsets, self.connectivity, cell_ids, rows, bad)
        return DomainGroup(_Cells, shape, (rows, cell_ids, count), count, start)


class StructuredTopology(_Topology):
    """Holds the cells of a structured grid, x fastest.

    Lines, quads or hexahedra in ``vtkStructuredGrid``'s order, iterated by
    (i, j, k).

    Parameters
    ----------
    point_dims : sequence of int
        One to three numbers of points, each at least 2.
    id_dtype : tack.ScalarType, optional
        ``tack.i32`` or ``tack.i64``; by default ``i32`` unless the grid's
        ids need ``i64``.
    device : str or tack.Device, optional
        Device of the topology; by default the default device.
    offset : sequence of int, optional
        The grid index of its first point in a larger grid, one per axis
        (VTK's extent's start; zeros by default): a piece ``split`` cut, or an
        image whose extent starts elsewhere. What depends on a cell's place in
        the whole grid -- ``tetrahedralize``'s alternating splits -- reads it,
        so neighbouring pieces agree.

    Raises
    ------
    ValueError
        If ``point_dims`` is not one to three sizes of at least 2, or
        ``offset`` has not one index per axis.
    """

    _KINDS = {1: (_StructuredLines, shapes.Line), 2: (_StructuredQuads, shapes.Quad),
              3: (_StructuredHexahedra, shapes.Hexahedron)}

    def __init__(self, point_dims, id_dtype=None, device=None, offset=None):
        point_dims = tuple(int(d) for d in point_dims)
        if not 1 <= len(point_dims) <= 3 or min(point_dims) < 2:
            raise ValueError(f"point_dims must be 1 to 3 sizes of at least 2, not {point_dims}")
        offset = (0,) * len(point_dims) if offset is None else tuple(int(o) for o in offset)
        if len(offset) != len(point_dims):
            raise ValueError(f"offset needs one index per axis ({len(point_dims)}), not "
                             f"{offset}")
        self.point_dims = point_dims
        self.offset = offset
        self.num_cells = math.prod(d - 1 for d in point_dims)
        self.num_points = math.prod(point_dims)
        self.id_dtype = ids.choose(id_dtype, max(self.num_points, 12 * self.num_cells))
        kind, shape = self._KINDS[len(point_dims)]
        dims = point_dims + (1,) * (3 - len(point_dims))
        # One group, kept: derived incidence is laid out per group.
        self._groups = [DomainGroup(kind, shape, (*dims, self.num_cells), self.num_cells, 0)]
        # It holds no arrays, so its device is the one it is made for: ``device``,
        # or the default device when it is made.
        self._found_device = backend_of(device)

    @classmethod
    def _assembled(cls, point_dims, offset, id_dtype, backend):
        """``StructuredTopology(point_dims, id_dtype, backend, offset)`` without its
        checks or conversions: ``point_dims`` and ``offset`` tuples of Python ints of
        one length (1 to 3, sizes at least 2), ``id_dtype`` one ``ids.choose`` gives
        for them, ``backend`` a backend. For the thousands of boxes of an AMR
        hierarchy (``test_assembled_datasets_are_constructed_ones``)."""
        out = cls.__new__(cls)
        out.point_dims = point_dims
        out.offset = offset
        dims = point_dims + (1,) * (3 - len(point_dims))
        nx, ny, nz = dims
        cells = (nx - 1) * max(ny - 1, 1) * max(nz - 1, 1)
        out.num_cells = cells
        out.num_points = nx * ny * nz
        out.id_dtype = id_dtype
        kind, shape = cls._KINDS[len(point_dims)]
        out._groups = [DomainGroup(kind, shape, (*dims, cells), cells, 0)]
        out._found_device = backend
        return out

    def _moved(self, target):
        return StructuredTopology(self.point_dims, id_dtype=self.id_dtype, device=target,
                                  offset=self.offset)

    def groups(self):
        return self._groups

    def point_grids(self):
        """Gives its points as grids in which the cells around a point are its neighbours by index.

        ``project`` and ``gradients`` at points read them and then need no point
        links.

        Returns
        -------
        tuple
            One grid, ``(cx, cy, cz, nx, ny, nz, grids, cell_start,
            point_start)``: cells and points along each axis (one cell and one
            point along an axis it lacks), the number of grids, and its one
            grid's place, 0.
        """
        dims = tuple(self.point_dims) + (1,) * (3 - len(self.point_dims))
        zero = tack.zeros((1,), self.id_dtype, device=self.device)
        return [(dims[0] - 1, max(dims[1] - 1, 1), max(dims[2] - 1, 1), *dims, zero, zero,
                 zero)]


# ── Derived faces ───────────────────────────────────────────────────

# A triangle's fourth point in a face's row.
_NO_POINT = tack.constant(-1, tack.i32)


@tack.func
def _order(a, b):
    return min(a, b), max(a, b)


@tack.kernel
def _emit_faces(cells, start, rows, kinds, owners):
    # kinds: the cell's own face shape, whose points a collapsed face's row has
    # fewer of (_orientation).
    for c in cells:
        first = start + cells.index(c) * cells.NUM_FACES
        for f in range(cells.NUM_FACES):
            rows[first + f] = _face_row(cells, c, f)
            kinds[first + f] = cells.face_shape(f)
            owners[first + f] = [cells.entity_id(c), f]


@tack.func
def _without_repeats(row):
    # The points that differ from the one before them, cyclically, in the cell's
    # walk, padded with _NO_POINT: (a, a, b, c) is (a, b, c). A face left with fewer
    # than three points is degenerate and keeps its row.
    # Start from the first point; n counts the points kept.
    out = [row[0], _NO_POINT, _NO_POINT, _NO_POINT]
    n = 1
    # Keep each real point that differs from the one before it.
    for i in range(1, 4):
        if row[i] != _NO_POINT and row[i] != row[i - 1]:
            out[n] = row[i]
            n += 1
    # The walk is a loop: a last point equal to the first is the same point.
    if n > 1 and out[n - 1] == out[0]:
        out[n - 1] = _NO_POINT
        n -= 1
    # Fewer than three points is no polygon: give the row back as it was.
    if n < 3:
        out = row
    return out


@tack.func
def _face_row(cells, c, f):
    # Face f of cell c as the cell walks it, padded with _NO_POINT. A face that
    # names a corner twice in a row (a collapsed hexahedron's) is the polygon of its
    # distinct corners, so it matches its neighbour's; only such a face takes the
    # slow branch.
    # The face's point ids in the cell's walk, _NO_POINT for a line's or a
    # triangle's missing ones.
    n = cells.face_num_points(f)
    p0 = cells.point_id(c, cells.face_corner(f, 0))
    p1 = cells.point_id(c, cells.face_corner(f, 1))
    p2 = cells.point_id(c, cells.face_corner(f, 2)) if n >= 3 else _NO_POINT
    p3 = cells.point_id(c, cells.face_corner(f, 3)) if n == 4 else _NO_POINT
    row = [p0, p1, p2, p3]
    # Any two neighbours equal, the last and the first included, take the slow
    # branch; a line has nothing to repeat.
    last = p3 if n == 4 else p2
    if n >= 3 and (p0 == p1 or p1 == p2 or p2 == p3 or last == p0):
        row = _without_repeats(row)
    return row


@tack.func
def _row_points(row):
    # The number of points of a row: a line's, a triangle's or a quadrilateral's.
    return 2 if row[2] == _NO_POINT else (3 if row[3] == _NO_POINT else 4)


@tack.func
def _row_kind(row):
    # The shape a row is, from its padding (the cell's own face shape may have more points).
    return (shapes.LINE if row[2] == _NO_POINT else
            (shapes.TRIANGLE if row[3] == _NO_POINT else shapes.QUAD))


@tack.func
def _degenerate(row):
    # Whether a polygon's row (its pads, _NO_POINT, last) names fewer than three
    # different point ids: a face collapsed to an edge or a point, which keeps its
    # row. Only ids are compared.
    # Count the distinct ids: each point after the first counts if it is real and
    # equals none before it.
    count = 1
    if row[1] != row[0]:
        count += 1
    if row[2] != _NO_POINT and row[2] != row[0] and row[2] != row[1]:
        count += 1
    if row[3] != _NO_POINT and row[3] != row[0] and row[3] != row[1] and row[3] != row[2]:
        count += 1
    return 1 if count < 3 else 0


@tack.func
def _is_degenerate(kinds, rows, f):
    # Whether face f is a polygon collapsed to an edge or a point (a line is a 2D
    # mesh's face; a polygon has no row): 1 if so, never a boundary face.
    return 1 if kinds[f] != shapes.LINE and kinds[f] != shapes.POLYGON and _degenerate(
        rows[f]) == 1 else 0


@tack.func
def _kind_points(kind):
    return 2 if kind == shapes.LINE else (3 if kind == shapes.TRIANGLE else 4)


@tack.func
def _key_of(row):
    # The row's points in increasing order, a triangle's or a line's pads last
    # (as _face_keys orders them).
    a, b = _order(row[0], row[1])
    key = [a, b, row[2], row[3]]
    if row[2] != _NO_POINT and row[3] == _NO_POINT:
        b, c = _order(b, row[2])
        a, b = _order(a, b)
        key = [a, b, c, row[3]]
    elif row[3] != _NO_POINT:
        c, d = _order(row[2], row[3])
        a, c = _order(a, c)
        b, d = _order(b, d)
        b, c = _order(b, c)
        key = [a, b, c, d]
    return key


@tack.kernel
def _face_bucket_counts(cells, counts):
    # How many faces each point is the lowest point of: its bucket's size.
    for c in cells:
        for f in range(cells.NUM_FACES):
            low = cells.point_id(c, cells.face_corner(f, 0))
            for k in range(1, cells.face_num_points(f)):
                low = min(low, cells.point_id(c, cells.face_corner(f, k)))
            tack.atomic_add(counts, low, 1)


@tack.kernel
def _square_counts(counts, squares, chunk, nchunks, nbuckets):
    # Each chunk of buckets' sum of squared sizes: a bucket of k faces costs
    # about k * k to insertion-sort.
    for c in range(nchunks):
        total = tack.i64(0)
        for b in range(c * chunk, min(c * chunk + chunk, nbuckets)):
            k = tack.i64(counts[b])
            total += k * k
        squares[c] = total


#: The most faces one point's bucket may hold before the sorted path takes the
#: mesh: one thread insertion-sorts a bucket.
_CROWDED = 8192

#: The most insertion-sorting work a face may cost, on average, as the sum of
#: the buckets' squared sizes over the faces: 6 for generated hexahedra, 24
#: for tetrahedra (45 with their point ids shuffled), 65 for a real
#: tetrahedral mesh, all far cheaper sorted in buckets than by the sort.
_SORT_WORK = 512


def _face_buckets_affordable(counts, nbuckets, total):
    """Whether the face buckets (``counts`` faces a point) are cheap to sort one
    thread a bucket. A few crowded points are: a real mesh of 8.7M tetrahedra
    had one point of 266 faces among 1.5M, and a single cap of 256 sent it
    whole to the sorted path (930 ms where buckets take a fraction). A mesh of
    them is not: a star of tetrahedra round one point (``_star_of_tetrahedra``)
    is all one bucket."""
    nchunks = (nbuckets + _CHUNK - 1) // _CHUNK
    largest = tack.empty((nchunks,), tack.i32)
    _largest_counts(counts, largest, _CHUNK, nchunks, nbuckets)
    if int(largest.numpy().max()) > _CROWDED:
        return False
    squares = tack.empty((nchunks,), tack.i64)
    _square_counts(counts, squares, _CHUNK, nchunks, nbuckets)
    return int(squares.numpy().sum()) <= _SORT_WORK * total


@tack.kernel
def _place_faces(cells, start, starts, fill, records, lo, hi, base):
    # Each (cell, face) whose lowest point is in [lo, hi) straight into its
    # bucket, as one record: the rest of its key and its entry (one write to
    # one place), at its bucket's start less base. The lowest point is the
    # bucket's, so records compare only within a bucket.
    for c in cells:
        # A face's lowest point is one of the cell's: a cell with none in
        # [lo, hi) has no face there, and in a pass over part of the points
        # (point ids follow cell ids in a mesh) most cells are such.
        least = cells.point_id(c, 0)
        most = least
        for j in range(1, cells.NUM_POINTS):
            least = min(least, cells.point_id(c, j))
            most = max(most, cells.point_id(c, j))
        if least < hi and most >= lo:
            first = start + cells.index(c) * cells.NUM_FACES
            for f in range(cells.NUM_FACES):
                key = _key_of(_face_row(cells, c, f))
                if key[0] >= lo and key[0] < hi:
                    slot = starts[key[0]] - base + tack.atomic_add(fill, key[0], 1)
                    records[slot] = [key[1], key[2], key[3], first + f]


@tack.func
def _before_record(a, b):
    # Record a before record b, in one bucket: by key, component by component,
    # then by entry, so the order is the stable sort's.
    less = 0
    if a[0] != b[0]:
        less = 1 if a[0] < b[0] else 0
    elif a[1] != b[1]:
        less = 1 if a[1] < b[1] else 0
    elif a[2] != b[2]:
        less = 1 if a[2] < b[2] else 0
    else:
        less = 1 if a[3] < b[3] else 0
    return less


@tack.func
def _same_key(a, b):
    # Records of one bucket with the same face key.
    return 1 if a[0] == b[0] and a[1] == b[1] and a[2] == b[2] else 0


#: Buckets of at most this many records are sorted in the thread's own arrays.
_SMALL_BUCKET = tack.constant(32)


@tack.kernel
def _sort_face_buckets(starts, records, lo, hi, base):
    # Each bucket's records in order (insertion): a bucket's records lie
    # together, so this reads and writes memory a thread has to itself. A
    # small bucket is read once into local arrays, its order found there by
    # insertion on one-byte indices, and its records written back in that
    # order. Sorted in place in global memory, each step of the insertion
    # waited for a load and a store of a whole record: on CUDA (RTX 4060 Ti)
    # the sort took 41 of a 5M-tetrahedron derivation's 70 ms (buckets of
    # about 23 records) and 22 of a 5M-hexahedron's 69. A larger bucket is
    # sorted in place. The buckets [lo, hi), their records from base.
    for b in range(lo, hi):
        k0 = tack.local_array_like(starts, _SMALL_BUCKET)
        k1 = tack.local_array_like(starts, _SMALL_BUCKET)
        k2 = tack.local_array_like(starts, _SMALL_BUCKET)
        k3 = tack.local_array_like(starts, _SMALL_BUCKET)
        order = tack.local_array(tack.u8, _SMALL_BUCKET)
        begin = starts[b] - base
        end = starts[b + 1] - base
        n = end - begin
        if n <= _SMALL_BUCKET:
            for i in range(n):
                r = records[begin + i]
                k0[i] = r[0]
                k1[i] = r[1]
                k2[i] = r[2]
                k3[i] = r[3]
                j = i - 1
                while j >= 0:
                    o = order[j]
                    if _before_record(r, [k0[o], k1[o], k2[o], k3[o]]) == 0:
                        break
                    order[j + 1] = o
                    j -= 1
                order[j + 1] = tack.u8(i)
            for i in range(n):
                o = order[i]
                records[begin + i] = [k0[o], k1[o], k2[o], k3[o]]
        else:
            for i in range(begin + 1, end):
                r = records[i]
                j = i - 1
                while j >= begin and _before_record(r, records[j]) == 1:
                    records[j + 1] = records[j]
                    j -= 1
                records[j + 1] = r


@tack.kernel
def _bucket_face_counts(starts, records, counts, nbuckets):
    # Each bucket's faces: its runs of equal keys.
    for b in range(nbuckets):
        k = 0
        for i in range(starts[b], starts[b + 1]):
            if i == starts[b] or _same_key(records[i], records[i - 1]) == 0:
                k += 1
        counts[b] = k


@tack.kernel
def _assign_faces(starts, records, first, side_face, side_slot, too_many, nbuckets):
    # Each run of equal keys is a face, numbered from the faces of earlier
    # buckets: each of its entries learns which, and its slot (the first entry,
    # the lowest, is side 0).
    for b in range(nbuckets):
        face = first[b] - 1
        slot = 0
        for i in range(starts[b], starts[b + 1]):
            if i == starts[b] or _same_key(records[i], records[i - 1]) == 0:
                face += 1
                slot = 0
            else:
                slot += 1
                if slot == 2:
                    tack.atomic_add(too_many, 0, 1)
            e = records[i][3]
            side_face[e] = face
            side_slot[e] = slot


@tack.kernel
def _side_zero_rows(cells, start, side_face, side_slot, face_rows, face_kinds, face_sides,
                    orientation):
    # The faces' rows, kinds and side 0 from the cells that are their side 0,
    # in the cells' order; a side 0 walks its face's row, orientation 0.
    for c in cells:
        first = start + cells.index(c) * cells.NUM_FACES
        for f in range(cells.NUM_FACES):
            e = first + f
            if side_slot[e] == 0:
                face = side_face[e]
                row = _face_row(cells, c, f)
                face_rows[face] = row
                face_kinds[face] = _row_kind(row)
                face_sides[face] = [cells.entity_id(c), f, -1, -1]
                # Orientation 0, plus the collapsed flag when the cell's face has
                # more points than the row.
                collapsed = cells.face_num_points(f) > _row_points(row)
                orientation[e] = _COLLAPSED_SIDE if collapsed else 0


@tack.kernel
def _side_one_rows(cells, start, side_face, side_slot, face_rows, face_sides, orientation, bad):
    # Side 1 of each face, and its orientation against the face's row.
    for c in cells:
        first = start + cells.index(c) * cells.NUM_FACES
        for f in range(cells.NUM_FACES):
            e = first + f
            if side_slot[e] == 1:
                face = side_face[e]
                face_sides[face][2] = cells.entity_id(c)
                face_sides[face][3] = f
                o = _orientation(_face_row(cells, c, f), face_rows[face],
                                 cells.face_num_points(f))
                if o < 0:
                    orientation[e] = 0
                    tack.atomic_add(bad, 0, 1)
                else:
                    orientation[e] = o


@tack.kernel
def _face_keys(rows, keys):
    # The face's points in increasing order, the pads (-1) of a triangle or a
    # line kept last.
    for k in range(keys.shape[0]):
        row = rows[k]
        a, b = _order(row[0], row[1])
        if row[2] == _NO_POINT:
            keys[k] = [a, b, row[2], row[3]]
        elif row[3] == _NO_POINT:
            b, c = _order(b, row[2])
            a, b = _order(a, b)
            keys[k] = [a, b, c, row[3]]
        else:
            c, d = _order(row[2], row[3])
            a, c = _order(a, c)
            b, d = _order(b, d)
            b, c = _order(b, c)
            keys[k] = [a, b, c, d]


@tack.func
def _orientation(mine, face, corners):
    # ``2 * r + reflected``: where this side's first point sits in the face's
    # row (side 0's order), and whether the side lists the points the other
    # way round; -1 if it goes round neither way. ``corners``, the number of
    # points of the cell's own face: more than the row's, and _COLLAPSED_SIDE is added.
    n = 2 if mine[2] == _NO_POINT else (3 if mine[3] == _NO_POINT else 4)
    r = 0
    for j in range(n):
        if face[j] == mine[0]:
            r = j
    after = r + 1 if r + 1 < n else 0
    before = r - 1 if r > 0 else n - 1
    result = -1
    # A line's points are the same forwards and back from its second: the
    # side that starts there is reflected, as side 1 of a 3D face is.
    if face[after] == mine[1] and (n > 2 or r == 0):
        result = 2 * r
    elif face[before] == mine[1]:
        result = 2 * r + 1
    # The cell's face has more points than the row: it is collapsed, say so.
    if result >= 0 and corners > n:
        result += _COLLAPSED_SIDE
    return result


@tack.kernel
def _faces_from_runs(order, offsets, rows, kinds, owners, face_rows, face_kinds, face_sides,
                     side_face, side_slot, orientation, too_many, bad, count):
    # Each run of equal keys is a face: its row (side 0's), kind and two sides;
    # each of its entries learns its face, slot and orientation, in this one pass
    # over the runs (a separate pass over the entries read every face row again,
    # at random).
    for r in range(count):
        begin = offsets[r]
        end = offsets[r + 1]
        first = order[begin]
        face = rows[first]
        face_rows[r] = face
        face_kinds[r] = _row_kind(face)
        o0 = owners[first]
        o1 = owners[order[begin + 1]] if end - begin > 1 else [-1, -1]
        face_sides[r] = [o0[0], o0[1], o1[0], o1[1]]
        if end - begin > 2:
            tack.atomic_add(too_many, 0, 1)
        for i in range(begin, end):
            s = order[i]
            side_face[s] = r
            side_slot[s] = i - begin
            o = _orientation(rows[s], face, _kind_points(kinds[s]))
            if o < 0:
                orientation[s] = 0
                tack.atomic_add(bad, 0, 1)
            else:
                orientation[s] = o


@tack.kernel
def _select_kind(face_kinds, kind, flags):
    for f in range(face_kinds.shape[0]):
        flags[f] = 1 if face_kinds[f] == kind else 0


@tack.kernel
def _gather_kind(flags, slots, face_rows, face_sides, ids, rows, sides):
    for f in range(flags.shape[0]):
        if flags[f] == 1:
            s = slots[f]
            ids[s] = f
            rows[s] = face_rows[f]
            sides[s] = face_sides[f]


@tack.func
def _before(i, j, k, nx, ny, a, b, c):
    """How many points before (i, j, k), x fastest, have their own i < a, j < b and
    k < c: on a grid, the entities of one kind that start at earlier points."""
    across = min(nx, a)
    n = min(k, c) * across * min(ny, b)
    if k < c:
        n += min(j, b) * across
        if j < b:
            n += min(i, a)
    return n


@tack.kernel
def _structured_faces_by_cell(cells, nx, ny, nz, solid, face_axis, face_high, face_turned,
                              side_face, side_slot, side_orientation, face_rows, face_kinds,
                              face_sides):
    # A structured grid's faces, one pass over the cells, no sort: each local
    # face's normal axis and side are the shape's (face_axis, face_high), so its
    # face id follows from the cell's (i, j, k), numbered as the general
    # derivation's sort numbers faces (by smallest point, then z-, y-, x-normal
    # in 3D, the edge along x before the edge along y in 2D). Side 0 is the cell
    # below the face along its normal, or the only one on the boundary, and its
    # face is the face's row; side 1's orientation is the shape's (face_turned).
    cx = nx - 1
    cy = ny - 1
    cz = nz - 1
    for c in cells:
        e = cells.entity_id(c)
        ci = e % cx
        rest = e // cx
        cj = rest % max(cy, 1)
        ck = rest // max(cy, 1)
        first = cells.index(c) * cells.NUM_FACES
        for lf in range(cells.NUM_FACES):
            axis = face_axis[lf]
            high = face_high[lf]
            i = ci + (high if axis == 0 else 0)
            j = cj + (high if axis == 1 else 0)
            k = ck + (high if axis == 2 else 0)
            pos = ci if axis == 0 else (cj if axis == 1 else ck)
            f = e - e
            if solid == 1:
                f = (_before(i, j, k, nx, ny, nx, cy, cz) + _before(i, j, k, nx, ny, cx, ny, cz)
                     + _before(i, j, k, nx, ny, cx, cy, nz))
                z_here = 1 if i < cx and j < cy else 0
                y_here = 1 if i < cx and k < cz else 0
                if axis == 0:
                    f += z_here + y_here
                elif axis == 1:
                    f += z_here
            else:
                f = _before(i, j, k, nx, ny, cx, ny, 1) + _before(i, j, k, nx, ny, nx, cy, 1)
                if axis == 0:
                    f += 1 if i < cx else 0
            slot = 1 if high == 0 and pos > 0 else 0
            side_face[first + lf] = f
            side_slot[first + lf] = slot
            side_orientation[first + lf] = face_turned[lf] if slot == 1 else 0
            if slot == 0:
                n = cells.face_num_points(lf)
                p0 = cells.point_id(c, cells.face_corner(lf, 0))
                p1 = cells.point_id(c, cells.face_corner(lf, 1))
                p2 = cells.point_id(c, cells.face_corner(lf, 2)) if n >= 3 else _NO_POINT
                p3 = cells.point_id(c, cells.face_corner(lf, 3)) if n == 4 else _NO_POINT
                face_rows[f] = [p0, p1, p2, p3]
                face_kinds[f] = cells.face_shape(lf)
                face_sides[f][0] = e
                face_sides[f][1] = lf
            else:
                face_sides[f][2] = e
                face_sides[f][3] = lf


# The shapes' corner tables, read on the host for the structured tables.
_HEXAHEDRON_FACE_CORNERS = shapes._HEXAHEDRON_FACES
_HEXAHEDRON_EDGE_CORNERS = shapes._HEXAHEDRON_EDGES
_QUAD_EDGE_CORNERS = shapes._QUAD_EDGES


def _corner_offset(j):
    """A structured cell's corner ``j`` as (di, dj, dk), VTK's order: the formula
    ``_StructuredHexahedra.point_id`` and ``by_id._GridCells`` use."""
    return ((j ^ (j >> 1)) & 1, (j >> 1) & 1, j >> 2)


_FACE_TABLES = {}


def _structured_face_tables(shape):
    """Per local face of a structured cell (``Hexahedron``, or ``Quad`` whose faces
    are its edges): its normal axis, whether it is the cell's high side on it,
    and the orientation its cell has as the face's side 1 -- read once from the
    general derivation of a tiny grid, so the two cannot disagree. The tiny grid
    is on the CPU whatever device asks first: the tables are host arrays, and
    the kernels compiled for them are the CPU's every time."""
    if shape not in _FACE_TABLES:
        solid = shape.DIMENSION == 3
        axis, high = [], []
        for lf in range(shape.NUM_FACES):
            corners = ([_HEXAHEDRON_FACE_CORNERS[4 * lf + m] for m in range(4)] if solid
                       else [_QUAD_EDGE_CORNERS[2 * lf + m] for m in range(2)])
            offsets = [_corner_offset(int(cc)) for cc in corners]
            for a in range(3 if solid else 2):
                values = {o[a] for o in offsets}
                if len(values) == 1:
                    axis.append(a)
                    high.append(values.pop())
                    break
        with tack.device("cpu"):
            tiny = StructuredTopology((3, 3, 3) if solid else (3, 3))
            faces = Faces._derive_sorted(tiny)
            slots = faces.side_slot.numpy()
            orientations = faces.side_orientation.numpy()
        turned = [0] * shape.NUM_FACES
        for s_, (slot, orientation) in enumerate(zip(slots, orientations)):
            if slot == 1:
                turned[s_ % shape.NUM_FACES] = int(orientation)
        _FACE_TABLES[shape] = (np.array(axis, np.int32), np.array(high, np.int32),
                               np.array(turned, np.int32))
    return _FACE_TABLES[shape]


# ── Faces of shaped cells and polyhedra together ─────────────────────

@tack.kernel
def _polyhedral_candidates(face_offsets, flags):
    # A polyhedral face a shaped cell may share: three or four points (a polygon's
    # edge, two). Faces with both sides taken are matched too, so that a shaped
    # cell's face on one is found and refused (_classify_runs), not left a face
    # of its own.
    for f in range(flags.shape[0]):
        n = face_offsets[f + 1] - face_offsets[f]
        flags[f] = 1 if n >= 2 and n <= 4 else 0


@tack.kernel
def _candidate_rows(flags, slots, face_offsets, face_points, at, rows, kinds, candidates):
    # The candidates' rows and kinds after the shaped cells' entries (from ``at``),
    # and which polyhedral face each is.
    for f in range(flags.shape[0]):
        if flags[f] == 1:
            k = at + slots[f]
            begin = face_offsets[f]
            n = face_offsets[f + 1] - begin
            rows[k] = [face_points[begin], face_points[begin + 1],
                       face_points[begin + 2] if n >= 3 else _NO_POINT,
                       face_points[begin + 3] if n == 4 else _NO_POINT]
            kinds[k] = (shapes.QUAD if n == 4 else
                        (shapes.TRIANGLE if n == 3 else shapes.LINE))     # a polygon's edge
            candidates[slots[f]] = f


@tack.kernel
def _classify_runs(order, offsets, shaped, candidates, sides, fresh, problems, count):
    # Per run of equal keys: a face of shaped cells only (fresh, numbered after the
    # polyhedral faces), or a polyhedral face with at most one shaped cell beside
    # it and a side free for it. A polyhedral face counts the cells it has
    # (one or two). problems: [0] more than two cells, [1] two polyhedral faces
    # of the same points.
    for r in range(count):
        polyhedral = 0
        cells = 0
        for i in range(offsets[r], offsets[r + 1]):
            e = order[i]
            if e >= shaped:
                polyhedral += 1
                f = candidates[e - shaped]
                cells += (1 if sides[f][0] >= 0 else 0) + (1 if sides[f][2] >= 0 else 0)
            else:
                cells += 1
        fresh[r] = 1 if polyhedral == 0 else 0
        if polyhedral > 1:
            tack.atomic_add(problems, 1, 1)
        elif cells > 2:
            tack.atomic_add(problems, 0, 1)


@tack.kernel
def _polyhedral_face_rows(face_offsets, face_points, sides_in, face_rows, face_kinds,
                          face_sides):
    # The polyhedral faces' records under their own ids: a row of three or four
    # points, or none (-1s) for a polygon of more, whose points stay in
    # face_points.
    for f in range(sides_in.shape[0]):
        begin = face_offsets[f]
        n = face_offsets[f + 1] - begin
        if n <= 4:
            face_rows[f] = [face_points[begin], face_points[begin + 1],
                            face_points[begin + 2] if n >= 3 else _NO_POINT,
                            face_points[begin + 3] if n == 4 else _NO_POINT]
            face_kinds[f] = (shapes.LINE if n == 2 else
                             (shapes.TRIANGLE if n == 3 else shapes.QUAD))
        else:
            face_rows[f] = [_NO_POINT, _NO_POINT, _NO_POINT, _NO_POINT]
            face_kinds[f] = shapes.POLYGON
        face_sides[f] = sides_in[f]


@tack.kernel
def _mixed_faces_from_runs(order, offsets, rows, kinds, owners, candidates, shaped, fresh,
                           first_fresh, polyhedral, face_rows, face_kinds, face_sides,
                           side_face, side_slot, orientation, problems, count):
    # Each run's face: a fresh one, its row and sides from its shaped cells' entries
    # as _faces_from_runs makes them; or a polyhedral face, whose free side its
    # shaped cell takes -- side 0 walking it as stored, side 1 the other way.
    # problems: [2] a cell face that goes round its face's points neither way,
    # [3] a shaped cell walking a polyhedral face the way of the side it cannot
    # take (both cells wound the same way).
    for r in range(count):
        begin = offsets[r]
        end = offsets[r + 1]
        if fresh[r] == 1:
            face = polyhedral + first_fresh[r]
            first = order[begin]
            row = rows[first]
            face_rows[face] = row
            face_kinds[face] = _row_kind(row)
            o0 = owners[first]
            o1 = owners[order[begin + 1]] if end - begin > 1 else [-1, -1]
            face_sides[face] = [o0[0], o0[1], o1[0], o1[1]]
            for i in range(begin, min(end, begin + 2)):
                s = order[i]
                side_face[s] = face
                side_slot[s] = i - begin
                o = _orientation(rows[s], row, _kind_points(kinds[s]))
                if o < 0:
                    orientation[s] = 0
                    tack.atomic_add(problems, 2, 1)
                else:
                    orientation[s] = o
        else:
            face = -1
            s = -1
            for i in range(begin, end):
                e = order[i]
                if e >= shaped:
                    face = candidates[e - shaped]
                else:
                    s = e
            if s >= 0 and face >= 0:
                slot = 0 if face_sides[face][0] < 0 else 1
                face_sides[face][2 * slot] = owners[s][0]
                face_sides[face][2 * slot + 1] = owners[s][1]
                side_face[s] = face
                side_slot[s] = slot
                o = _orientation(rows[s], face_rows[face], _kind_points(kinds[s]))
                if o < 0:
                    orientation[s] = 0
                    tack.atomic_add(problems, 2, 1)
                else:
                    orientation[s] = o
                    if o % 2 != slot:
                        tack.atomic_add(problems, 3, 1)


@tack.kernel
def _wound_into_only_cell(face_sides, problems):
    # [4]: a face with side 1 and no side 0 (wound into its only cell).
    for f in range(face_sides.shape[0]):
        if face_sides[f][0] < 0 and face_sides[f][2] >= 0:
            tack.atomic_add(problems, 4, 1)


def _polyhedral_sides_in(topology):
    """A mixed topology's polyhedral faces' sides (``[cell0, local0, cell1,
    local1]``, -1 where none) from its polyhedra's ``cell_faces``, checked."""
    from tack.dataset.polyhedra import _count_sides, _scatter_sides, _side_problems

    nfp = topology.num_polyhedral_faces
    nc = topology.num_cells
    counts = tack.zeros((2 * nfp,), tack.i32)
    bad = tack.zeros((1,), tack.i32)
    if nc:
        _count_sides(topology.cell_face_offsets, topology.cell_faces,
                     topology.cell_face_sides, counts, bad, nc, nfp)
    if bad[0]:
        raise ValueError(f"{bad[0]} cell -> face entries name no face, or a side other "
                         "than 0 or 1")
    problems = tack.zeros((3,), tack.i32)
    if nfp:
        _side_problems(counts, problems, nfp)
    if problems[0]:
        raise ValueError(f"{problems[0]} faces are on the same side of two polyhedra: "
                         "more than two cells share a face, or two claim the same side "
                         "of it")
    del counts
    sides_in = tack.empty((nfp,), tack.vec(4, topology.id_dtype))
    if nfp:
        sides_in.fill(-1)
        _scatter_sides(topology.cell_face_offsets, topology.cell_faces,
                       topology.cell_face_sides, sides_in, nc)
    return sides_in


# ── Mixed faces by buckets of records ───────────────────────────────
# _derive_mixed's faces by _derive_bucketed's counting sort: the shaped cells'
# (cell, face) records and the polyhedral faces a shaped cell may share placed
# under their lowest point, each bucket sorted by key and entry, and the runs
# read along the records rather than through a permutation.

#: A shaped entry's side_slot while it waits for the free side of the polyhedral
#: face it matched (_side_of_polyhedral_face).
_MATCHED = tack.constant(2)


@tack.kernel
def _candidate_bucket_counts(rows, counts):
    # The candidate polyhedral faces' buckets, by lowest point.
    for j in range(rows.shape[0]):
        key = _key_of(rows[j])
        tack.atomic_add(counts, key[0], 1)


@tack.kernel
def _place_candidates(rows, at, starts, fill, records):
    # Each candidate's record, its entry after the shaped cells' (from ``at``).
    for j in range(rows.shape[0]):
        key = _key_of(rows[j])
        slot = starts[key[0]] + tack.atomic_add(fill, key[0], 1)
        records[slot] = [key[1], key[2], key[3], at + j]


@tack.func
def _run_end(records, i, end):
    # The end of the run of equal keys that starts at i.
    j = i + 1
    while j < end and _same_key(records[j], records[i]) == 1:
        j += 1
    return j


@tack.kernel
def _mixed_bucket_counts(starts, records, shaped, candidates, sides, counts, problems,
                         nbuckets):
    # Each bucket's fresh faces (runs of shaped entries only), as _classify_runs
    # finds them, a polyhedral face counting the cells it has; problems: [0] more
    # than two cells, [1] two polyhedral faces of the same points.
    for b in range(nbuckets):
        fresh = 0
        end = starts[b + 1]
        i = starts[b]
        while i < end:
            j = _run_end(records, i, end)
            polyhedral = 0
            cells = 0
            for k in range(i, j):
                e = records[k][3]
                if e >= shaped:
                    polyhedral += 1
                    f = candidates[e - shaped]
                    cells += (1 if sides[f][0] >= 0 else 0) + (1 if sides[f][2] >= 0 else 0)
                else:
                    cells += 1
            if polyhedral == 0:
                fresh += 1
            if polyhedral > 1:
                tack.atomic_add(problems, 1, 1)
            elif cells > 2:
                tack.atomic_add(problems, 0, 1)
            i = j
        counts[b] = fresh


@tack.kernel
def _assign_mixed_faces(starts, records, shaped, first, polyhedral, candidates, side_face,
                        side_slot, nbuckets):
    # A fresh run's entries take its face, numbered after the polyhedral faces in
    # key order, and their slots (the first, lowest entry is side 0); a run with
    # a polyhedral face marks its shaped entry to take that face's free side.
    for b in range(nbuckets):
        face = polyhedral + first[b]
        end = starts[b + 1]
        i = starts[b]
        while i < end:
            j = _run_end(records, i, end)
            matched = -1
            for k in range(i, j):
                if records[k][3] >= shaped:
                    matched = candidates[records[k][3] - shaped]
            if matched < 0:
                for k in range(i, min(j, i + 2)):
                    e = records[k][3]
                    side_face[e] = face
                    side_slot[e] = k - i
                face += 1
            else:
                for k in range(i, j):
                    e = records[k][3]
                    if e < shaped:
                        side_face[e] = matched
                        side_slot[e] = _MATCHED
            i = j


@tack.kernel
def _side_of_polyhedral_face(cells, start, side_face, side_slot, face_rows, face_sides,
                             orientation, problems):
    # A shaped cell beside a polyhedral face takes its free side: side 0 walking
    # it as stored, side 1 the other way. problems: [2] a cell face that goes
    # round its face's points neither way, [3] one walking it the way of the side
    # it cannot take.
    for c in cells:
        first = start + cells.index(c) * cells.NUM_FACES
        for f in range(cells.NUM_FACES):
            e = first + f
            if side_slot[e] == _MATCHED:
                face = side_face[e]
                slot = 0 if face_sides[face][0] < 0 else 1
                face_sides[face][2 * slot] = cells.entity_id(c)
                face_sides[face][2 * slot + 1] = f
                side_slot[e] = slot
                o = _orientation(_face_row(cells, c, f), face_rows[face],
                                 cells.face_num_points(f))
                if o < 0:
                    orientation[e] = 0
                    tack.atomic_add(problems, 2, 1)
                else:
                    orientation[e] = o
                    if o % 2 != slot:
                        tack.atomic_add(problems, 3, 1)


class Faces(_OnItsArrays):
    """The faces of a topology's cells of the highest dimension, as global entities:
    a 3D mesh's polygons, a 2D mesh's edges.

    ``num_faces``; per face (by face id): ``kinds`` (``TRIANGLE``, ``QUAD`` or
    ``LINE``), ``rows`` (its point ids in side 0's outward order, a 4-vector
    padded with -1), ``sides`` (``[cell0, local0, cell1, local1]``, the second
    pair ``-1`` on the boundary). Per (cell, local face), in the topology's
    group layout: ``side_face`` (the face id), ``side_slot`` (0 if the cell
    is the face's side 0, else 1) and ``side_orientation``, ``2 * r +
    reflected``: the cell's first point of the face is point ``r`` of the
    face's row, and ``reflected`` is 1 when the cell goes round the face the
    other way (as side 1 does, its outward normal being opposite). ``groups()`` are the faces by shape,
    for ``for_each``; ``boundary()`` the faces with one side.

    A cell face that names a corner twice in a row (a collapsed hexahedron's
    quadrilateral) is the polygon of its distinct corners: its row, kind and
    matching are the triangle's, so it is one face with its neighbour's, and
    its side's orientation has ``_COLLAPSED_SIDE`` (8) added, ``face_position``
    sending each repeated corner to the row's one point. A face collapsed to an
    edge or a point is degenerate: it keeps its row, and ``boundary()`` leaves it out.
    """

    @classmethod
    def _derive(cls, topology):
        if isinstance(topology, StructuredTopology) and topology.dimension >= 2:
            return cls._derive_structured(topology)
        if topology.mixed:
            derived = cls._derive_mixed_bucketed(topology)
            return derived if derived is not None else cls._derive_mixed(topology)
        derived = cls._derive_bucketed(topology)
        return derived if derived is not None else cls._derive_sorted(topology)

    @classmethod
    def _derive_mixed(cls, topology):
        """The faces of shaped cells and polyhedra together. The polyhedral faces
        keep their stored ids (so a polyhedral view's ``face_id`` is a face here),
        and their sides from ``cell_faces``. A shaped cell's face of the same points
        as a polyhedral face with one side takes the other side: side 0 walking
        it as stored, or side 1 the other way round. The shaped cells' other faces
        are matched among themselves as ``_derive_sorted`` matches them and
        numbered after the polyhedral faces, in the order of their keys.

        The per-(cell, local face) arrays (``side_face``, ``side_slot``,
        ``side_orientation``) cover the shaped cells, at ``group_starts``; a
        polyhedron's are its ``cell_faces`` and ``cell_face_sides``. A polyhedral
        face of more than four points has kind ``POLYGON`` and no row: its points
        are the topology's ``face_points``."""
        self = cls()
        top = topology.dimension
        cell_groups = [g for g in topology.groups()
                       if g.shape.NUM_FACES and g.shape.DIMENSION == top]
        starts = np.concatenate([[0], np.cumsum([g.count * g.shape.NUM_FACES
                                                 for g in cell_groups])]).astype(int)
        shaped = int(starts[-1])
        self.group_starts = {g: int(s) for g, s in zip(cell_groups, starts[:-1])}
        self.id_dtype = idt = topology.id_dtype
        self.topology = topology
        nfp = topology.num_polyhedral_faces
        sides_in = _polyhedral_sides_in(topology)

        # The entries to match: every shaped cell's faces, then the polyhedral faces
        # a shaped cell may share (three or four points; a polygon's edges, two).
        flags = tack.empty((nfp,), tack.i32)
        slots = tack.empty((nfp,), idt)
        if nfp:
            _polyhedral_candidates(topology.face_offsets, flags)
        m = exclusive_scan(flags, slots, nfp) if nfp else 0
        total = shaped + m
        rows = tack.empty((total,), tack.vec(4, idt))
        kinds = tack.empty((total,), tack.i32)
        owners = tack.empty((total,), tack.vec(2, idt))
        candidates = tack.empty((max(m, 1),), idt)
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _emit_faces(group.view(), int(start), rows, kinds, owners)
        if m:
            _candidate_rows(flags, slots, topology.face_offsets, topology.face_points, shaped,
                            rows, kinds, candidates)
        del flags, slots

        problems = tack.zeros((5,), tack.i32)
        if total:
            keys = tack.empty((total,), tack.vec(4, idt))
            _face_keys(rows, keys)
            order, ordered = sorted_key_order(keys, topology.num_points, idt)
            offsets, runs = run_offsets(keys, order, ordered)
            del keys
            fresh = tack.empty((runs,), idt)
            _classify_runs(order, offsets, shaped, candidates, sides_in, fresh, problems, runs)
            first_fresh = tack.empty((runs,), idt)
            new = exclusive_scan(fresh, first_fresh, runs)
        else:
            runs = new = 0
        if problems[0]:
            raise ValueError(f"{problems[0]} faces are shared by more than two cells")
        if problems[1]:
            raise ValueError(f"{problems[1]} polyhedral faces have the same points as another "
                             "polyhedral face: a face two polyhedra share is stored once")
        count = nfp + new
        self.num_faces = count
        self.rows = tack.empty((count,), tack.vec(4, idt))
        self.kinds = tack.empty((count,), tack.i32)
        self.sides = tack.empty((count,), tack.vec(4, idt))
        self.side_face = tack.empty((shaped,), idt)
        self.side_slot = tack.empty((shaped,), tack.i32)
        self.side_orientation = tack.empty((shaped,), tack.i32)
        if nfp:
            _polyhedral_face_rows(topology.face_offsets, topology.face_points, sides_in,
                                  self.rows, self.kinds, self.sides)
        if runs:
            _mixed_faces_from_runs(order, offsets, rows, kinds, owners, candidates, shaped,
                                   fresh, first_fresh, nfp, self.rows, self.kinds, self.sides,
                                   self.side_face, self.side_slot, self.side_orientation,
                                   problems, runs)
        if count:
            _wound_into_only_cell(self.sides, problems)
        if problems[2]:
            raise ValueError(f"{problems[2]} cell faces do not go round their face's points "
                             "in either direction")
        if problems[3]:
            raise ValueError(f"{problems[3]} faces a polyhedron shares with a shaped cell are "
                             "wound the same way by both: a shape's faces wind out of it, so "
                             "the polyhedron's face must wind into the shape")
        if problems[4]:
            raise ValueError(f"{problems[4]} faces are wound into their only cell (side 1 "
                             "with no side 0); tack.dataset.polyhedra.orient turns them "
                             "around")
        self._groups = None
        self._boundary = None
        return self

    @classmethod
    def _derive_mixed_bucketed(cls, topology):
        """``_derive_mixed``'s faces -- the same ids, rows, sides and orientations --
        by ``_derive_bucketed``'s counting sort of the records themselves: the
        shaped cells' (cell, face) records and the polyhedral faces a shaped cell
        may share, each under its lowest point, each bucket sorted by key and
        entry. ``None`` where the buckets are crowded (``_derive_mixed`` takes
        those). On AhmedML (21.5M cells, 65.7M faces) its matching read each
        entry's row and owner through the sort's permutation, the derivation's
        largest kernel."""
        top = topology.dimension
        cell_groups = [g for g in topology.groups()
                       if g.shape.NUM_FACES and g.shape.DIMENSION == top]
        starts = np.concatenate([[0], np.cumsum([g.count * g.shape.NUM_FACES
                                                 for g in cell_groups])]).astype(int)
        shaped = int(starts[-1])
        idt = topology.id_dtype
        np_ = topology.num_points
        nfp = topology.num_polyhedral_faces
        sides_in = _polyhedral_sides_in(topology)

        # The polyhedral faces a shaped cell may share: three or four points (both
        # sides taken too, so that a shaped cell's face on one is refused).
        flags = tack.empty((nfp,), tack.i32)
        slots = tack.empty((nfp,), idt)
        if nfp:
            _polyhedral_candidates(topology.face_offsets, flags)
        m = exclusive_scan(flags, slots, nfp) if nfp else 0
        total = shaped + m
        if not total:
            return None
        crows = tack.empty((max(m, 1),), tack.vec(4, idt))
        ckinds = tack.empty((max(m, 1),), tack.i32)
        candidates = tack.empty((max(m, 1),), idt)
        if m:
            _candidate_rows(flags, slots, topology.face_offsets, topology.face_points, 0,
                            crows, ckinds, candidates)
        del flags, slots, ckinds

        counts = tack.zeros((np_,), tack.i32)
        for group in cell_groups:
            if group.count:
                _face_bucket_counts(group.view(), counts)
        if m:
            _candidate_bucket_counts(crows, counts)
        if not _face_buckets_affordable(counts, np_, total):
            return None
        bucket_starts = tack.empty((np_ + 1,), idt)
        exclusive_scan(counts, bucket_starts, np_, total=False, close=True)
        counts.fill(0)                                     # each bucket's fill now
        records = tack.empty((total,), tack.vec(4, idt))
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _place_faces(group.view(), int(start), bucket_starts, counts, records, 0, np_,
                             0)
        if m:
            _place_candidates(crows, shaped, bucket_starts, counts, records)
        del crows
        _sort_face_buckets(bucket_starts, records, 0, np_, 0)

        problems = tack.zeros((5,), tack.i32)
        _mixed_bucket_counts(bucket_starts, records, shaped, candidates, sides_in, counts,
                             problems, np_)
        if problems[0]:
            raise ValueError(f"{problems[0]} faces are shared by more than two cells")
        if problems[1]:
            raise ValueError(f"{problems[1]} polyhedral faces have the same points as another "
                             "polyhedral face: a face two polyhedra share is stored once")
        first = counts if idt == tack.i32 else tack.empty((np_,), idt)
        new = exclusive_scan(counts, first, np_)

        self = cls()
        self.group_starts = {g: int(s) for g, s in zip(cell_groups, starts[:-1])}
        self.id_dtype = idt
        self.topology = topology
        count = nfp + new
        self.num_faces = count
        self.rows = tack.empty((count,), tack.vec(4, idt))
        self.kinds = tack.empty((count,), tack.i32)
        self.sides = tack.empty((count,), tack.vec(4, idt))
        self.side_face = tack.empty((shaped,), idt)
        self.side_slot = tack.empty((shaped,), tack.i32)
        self.side_orientation = tack.empty((shaped,), tack.i32)
        _assign_mixed_faces(bucket_starts, records, shaped, first, nfp, candidates,
                            self.side_face, self.side_slot, np_)
        del records, counts, first, bucket_starts, candidates
        if nfp:
            _polyhedral_face_rows(topology.face_offsets, topology.face_points, sides_in,
                                  self.rows, self.kinds, self.sides)
        # Rows and sides from the cells, in their order: side 0's first, since
        # side 1's orientation reads its face's row; then the shaped cells beside
        # polyhedral faces.
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _side_zero_rows(group.view(), int(start), self.side_face, self.side_slot,
                                self.rows, self.kinds, self.sides, self.side_orientation)
        bad = tack.zeros((1,), tack.i32)
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _side_one_rows(group.view(), int(start), self.side_face, self.side_slot,
                               self.rows, self.sides, self.side_orientation, bad)
                _side_of_polyhedral_face(group.view(), int(start), self.side_face,
                                         self.side_slot, self.rows, self.sides,
                                         self.side_orientation, problems)
        if count:
            _wound_into_only_cell(self.sides, problems)
        if bad[0] or problems[2]:
            raise ValueError(f"{bad[0] + problems[2]} cell faces do not go round their face's "
                             "points in either direction")
        if problems[3]:
            raise ValueError(f"{problems[3]} faces a polyhedron shares with a shaped cell are "
                             "wound the same way by both: a shape's faces wind out of it, so "
                             "the polyhedron's face must wind into the shape")
        if problems[4]:
            raise ValueError(f"{problems[4]} faces are wound into their only cell (side 1 "
                             "with no side 0); tack.dataset.polyhedra.orient turns them "
                             "around")
        self._groups = None
        self._boundary = None
        return self

    @classmethod
    def _derive_bucketed(cls, topology):
        """Any topology's faces as ``_derive_sorted`` derives them -- the same ids,
        rows, sides and orientations -- by a counting sort of the records
        themselves: each (cell, face) counted under its lowest point, placed in
        its bucket once, each bucket sorted in place by key and entry, then the
        runs read along the records. ``None`` where a bucket would hold more
        than ``_CROWDED`` faces, or buckets crowded overall
        (``_face_buckets_affordable``: a point of thousands of faces): the sorted path
        takes those. At 20M hexahedra a third of the sorted path's time."""
        self = cls()
        top = topology.dimension
        cell_groups = [g for g in topology.groups()
                       if g.shape.NUM_FACES and g.shape.DIMENSION == top]
        starts = np.concatenate([[0], np.cumsum([g.count * g.shape.NUM_FACES
                                                 for g in cell_groups])]).astype(int)
        total = int(starts[-1])
        if not total:
            return None
        np_ = topology.num_points
        idt = topology.id_dtype
        counts = tack.zeros((np_,), tack.i32)
        for group in cell_groups:
            if group.count:
                _face_bucket_counts(group.view(), counts)
        if not _face_buckets_affordable(counts, np_, total):
            return None
        bucket_starts = tack.empty((np_ + 1,), idt)
        exclusive_scan(counts, bucket_starts, np_, total=False, close=True)
        counts.fill(0)                                     # each bucket's fill now
        records = tack.empty((total,), tack.vec(4, idt))
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _place_faces(group.view(), int(start), bucket_starts, counts, records, 0, np_,
                             0)
        _sort_face_buckets(bucket_starts, records, 0, np_, 0)
        # Each bucket's faces counted, then numbered along its records: two walks
        # of the buckets in place of per-record run flags and ids.
        _bucket_face_counts(bucket_starts, records, counts, np_)
        first = counts if idt == tack.i32 else tack.empty((np_,), idt)
        count = exclusive_scan(counts, first, np_)
        self.group_starts = {g: int(s) for g, s in zip(cell_groups, starts[:-1])}
        self.id_dtype = idt
        self.num_faces = count
        self.rows = tack.empty((count,), tack.vec(4, idt))
        self.kinds = tack.empty((count,), tack.i32)
        self.sides = tack.empty((count,), tack.vec(4, idt))
        self.side_face = tack.empty((total,), idt)
        self.side_slot = tack.empty((total,), tack.i32)
        self.side_orientation = tack.empty((total,), tack.i32)
        too_many = tack.zeros((1,), tack.i32)
        _assign_faces(bucket_starts, records, first, self.side_face, self.side_slot, too_many,
                      np_)
        if too_many[0]:
            raise ValueError(f"{too_many[0]} faces are shared by more than two cells")
        del records, counts, first, bucket_starts
        # Rows and sides from the cells, in their order: side 0's first, since
        # side 1's orientation reads its face's row.
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _side_zero_rows(group.view(), int(start), self.side_face, self.side_slot,
                                self.rows, self.kinds, self.sides, self.side_orientation)
        bad = tack.zeros((1,), tack.i32)
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _side_one_rows(group.view(), int(start), self.side_face, self.side_slot,
                               self.rows, self.sides, self.side_orientation, bad)
        if bad[0]:
            raise ValueError(f"{bad[0]} cell faces do not go round their face's points "
                             "in either direction")
        self._groups = None
        self._boundary = None
        return self

    @classmethod
    def _derive_sorted(cls, topology):
        """Any topology's faces: emitted by every cell, matched by a sort of their
        points."""
        self = cls()
        # Codimension 1 of the top dimension: a surface's edges, not also the
        # edges of its polygons' lines; a solid mesh's faces, not its triangles'.
        top = topology.dimension
        cell_groups = [g for g in topology.groups()
                       if g.shape.NUM_FACES and g.shape.DIMENSION == top]
        starts = np.concatenate([[0], np.cumsum([g.count * g.shape.NUM_FACES
                                                 for g in cell_groups])]).astype(int)
        total = int(starts[-1])
        self.group_starts = {g: int(s) for g, s in zip(cell_groups, starts[:-1])}
        self.id_dtype = idt = topology.id_dtype
        rows = tack.empty((total,), tack.vec(4, idt))
        kinds = tack.empty((total,), tack.i32)
        owners = tack.empty((total,), tack.vec(2, idt))
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _emit_faces(group.view(), int(start), rows, kinds, owners)

        self.side_face = tack.empty((total,), idt)
        self.side_slot = tack.empty((total,), tack.i32)
        self.side_orientation = tack.empty((total,), tack.i32)
        if total:
            keys = tack.empty((total,), tack.vec(4, idt))
            _face_keys(rows, keys)
            order, ordered = sorted_key_order(keys, topology.num_points, idt)
            offsets, count = run_offsets(keys, order, ordered)
        else:
            count = 0
        self.num_faces = count
        self.rows = tack.empty((count,), tack.vec(4, idt))
        self.kinds = tack.empty((count,), tack.i32)
        self.sides = tack.empty((count,), tack.vec(4, idt))
        if count:
            too_many = tack.zeros((1,), tack.i32)
            bad = tack.zeros((1,), tack.i32)
            _faces_from_runs(order, offsets, rows, kinds, owners, self.rows, self.kinds,
                             self.sides, self.side_face, self.side_slot, self.side_orientation,
                             too_many, bad, count)
            if too_many[0]:
                raise ValueError(f"{too_many[0]} faces are shared by more than two cells")
            if bad[0]:
                raise ValueError(f"{bad[0]} cell faces do not go round their face's points "
                                 "in either direction")
        self._groups = None
        self._boundary = None
        return self

    @classmethod
    def _derive_structured(cls, topology):
        """A structured grid's faces by arithmetic, one pass over the cells with no
        sort, numbered, sided and oriented exactly as the general derivation
        would (``_structured_face_tables``)."""
        self = cls()
        (group,) = topology.groups()
        solid = topology.dimension == 3
        nx, ny, nz = topology.point_dims + (1,) * (3 - len(topology.point_dims))
        cx, cy, cz = nx - 1, ny - 1, nz - 1
        total = group.count * group.shape.NUM_FACES
        self.group_starts = {group: 0}
        self.id_dtype = idt = topology.id_dtype
        count = (nx * cy * cz + cx * ny * cz + cx * cy * nz) if solid else (nx * cy + cx * ny)
        self.num_faces = count
        self.side_face = tack.empty((total,), idt)
        self.side_slot = tack.empty((total,), tack.i32)
        self.side_orientation = tack.empty((total,), tack.i32)
        self.rows = tack.empty((count,), tack.vec(4, idt))
        self.kinds = tack.empty((count,), tack.i32)
        self.sides = tack.empty((count,), tack.vec(4, idt))
        self.sides.fill(-1)
        axis, high, turned = _structured_face_tables(group.shape)
        _structured_faces_by_cell(group.view(), nx, ny, nz, 1 if solid else 0,
                                  tack.array(axis), tack.array(high), tack.array(turned),
                                  self.side_face, self.side_slot, self.side_orientation,
                                  self.rows, self.kinds, self.sides)
        self._groups = None
        self._boundary = None
        return self

    @on_inputs_device
    def groups(self, subset=None):
        """The faces (or those in ``subset``, a field of face ids) as one
        ``DomainGroup`` per face shape."""
        if subset is None and self._groups is not None:
            return self._groups
        idt = self.id_dtype
        ids_in = (ids.as_ids(subset, idt) if subset is not None
                  else tack.arange(self.num_faces, dtype=idt))
        n = ids_in.shape[0]
        kinds = _take_scalar(self.kinds, ids_in) if subset is not None else self.kinds
        rows = _take_vector(self.rows, ids_in) if subset is not None else self.rows
        sides = _take_vector(self.sides, ids_in) if subset is not None else self.sides
        groups = []
        for shape in (shapes.Line, shapes.Triangle, shapes.Quad):
            flags = tack.empty((n,), tack.i32)
            slots = tack.empty((n,), idt)
            if n:
                _select_kind(kinds, int(shape.ID), flags)
            count = exclusive_scan(flags, slots, n) if n else 0
            positions = tack.empty((count,), idt)
            group_rows = tack.empty((count,), tack.vec(4, idt))
            group_sides = tack.empty((count,), tack.vec(4, idt))
            if count:
                _gather_kind(flags, slots, rows, sides, positions, group_rows, group_sides)
            face_ids = _take_scalar(ids_in, positions) if count else positions
            groups.append(DomainGroup(_Faces, shape, (group_rows, face_ids, group_sides, count),
                                      count, 0))
        topology = getattr(self, "topology", None)
        if topology is not None and topology.mixed:
            # Polyhedral faces of more than four points: their points are the
            # topology's face_points, under their own (stored) ids.
            flags = tack.empty((n,), tack.i32)
            slots = tack.empty((n,), idt)
            if n:
                _select_kind(kinds, int(shapes.POLYGON), flags)
            count = exclusive_scan(flags, slots, n) if n else 0
            if count:
                positions = tack.empty((count,), idt)
                _compact_ids(flags, slots, positions)
                face_ids = _take_scalar(ids_in, positions)
                groups.append(DomainGroup(_PolygonFaces, shapes.Polygon,
                                          (topology.face_offsets, topology.face_points,
                                           face_ids, self.sides, count), count, 0))
        if subset is None:
            self._groups = groups
        return groups

    @on_inputs_device
    def boundary(self):
        """The ids of the faces with one side, a field of ``id_dtype``: the boundary
        side set."""
        if self._boundary is None:
            n = self.num_faces
            flags = tack.empty((n,), tack.i32)
            slots = tack.empty((n,), self.id_dtype)
            if n:
                _one_sided(self.sides, self.rows, self.kinds, flags)
            count = exclusive_scan(flags, slots, n) if n else 0
            boundary = tack.empty((count,), self.id_dtype)
            if count:
                _compact_ids(flags, slots, boundary)
            self._boundary = boundary
        return self._boundary


@tack.kernel
def _one_sided(sides, rows, kinds, flags):
    # A face of one cell, unless it is degenerate (_is_degenerate).
    for f in range(flags.shape[0]):
        flags[f] = 1 if sides[f][2] < 0 and _is_degenerate(kinds, rows, f) == 0 else 0


@tack.kernel
def _compact_ids(flags, slots, ids):
    for f in range(flags.shape[0]):
        if flags[f] == 1:
            ids[slots[f]] = f


@tack.kernel
def _take_scalar_kernel(values, ids, out):
    for i in range(ids.shape[0]):
        out[i] = values[ids[i]]


def _take_scalar(values, ids):
    out = tack.empty((ids.shape[0],), values.dtype)
    if ids.shape[0]:
        _take_scalar_kernel(values, ids, out)
    return out


def _take_vector(values, ids):
    out = tack.empty((ids.shape[0],), tack.vec(values._vector_n, values.scalar_dtype))
    if ids.shape[0]:
        _take_scalar_kernel(values, ids, out)
    return out


# ── Derived edges ───────────────────────────────────────────────────

@tack.kernel
def _emit_edges(cells, start, keys, signs):
    for c in cells:
        first = start + cells.index(c) * cells.NUM_EDGES
        for e in range(cells.NUM_EDGES):
            a = cells.point_id(c, cells.edge_corner(e, 0))
            b = cells.point_id(c, cells.edge_corner(e, 1))
            lo, hi = _order(a, b)
            keys[first + e] = [lo, hi]
            signs[first + e] = 1 if a < b else -1


@tack.kernel
def _face_edge_keys_at(face_offsets, face_points, keys, signs, at, n_faces):
    # A polyhedral face's edges, their keys from ``at``, their signs from 0 (an
    # array of the faces' own): edge j from its point j to the next.
    for f in range(n_faces):
        first = face_offsets[f]
        n = face_offsets[f + 1] - first
        for j in range(n):
            a = face_points[first + j]
            b = face_points[first + (j + 1 if j + 1 < n else 0)]
            lo, hi = _order(a, b)
            keys[at + first + j] = [lo, hi]
            signs[first + j] = 1 if a < b else -1


@tack.kernel
def _edges_from_runs(order, offsets, keys, edge_rows, side_edge, at, face_edge, count):
    # Each run's edge, and each entry's edge id: the shaped cells' entries (below
    # ``at``) into side_edge, the polyhedral faces' into face_edge from 0 -- two
    # arrays from the start, not one split by copies (0.28 s of AhmedML's edges).
    for r in range(count):
        edge_rows[r] = keys[order[offsets[r]]]
        for i in range(offsets[r], offsets[r + 1]):
            e = order[i]
            if e < at:
                side_edge[e] = r
            else:
                face_edge[e - at] = r


@tack.kernel
def _structured_edges_by_cell(cells, nx, ny, nz, edge_axis, edge_low, edge_sign, side_edge,
                              side_sign):
    # A structured grid's edge of each (cell, local edge), one pass over the
    # cells, no sort: each local edge's axis, low corner and direction are the
    # shape's, so its id follows from the cell's (i, j, k), numbered as the
    # general derivation's sort numbers edges (by low point, then along x, y, z).
    cx = nx - 1
    cy = ny - 1
    cz = nz - 1
    for c in cells:
        e = cells.entity_id(c)
        ci = e % cx
        rest = e // cx
        cj = rest % max(cy, 1)
        ck = rest // max(cy, 1)
        first = cells.index(c) * cells.NUM_EDGES
        for le in range(cells.NUM_EDGES):
            low = edge_low[le]
            i = ci + ((low ^ (low >> 1)) & 1)
            j = cj + ((low >> 1) & 1)
            k = ck + (low >> 2)
            g = (_before(i, j, k, nx, ny, cx, ny, nz) + _before(i, j, k, nx, ny, nx, cy, nz)
                 + _before(i, j, k, nx, ny, nx, ny, cz))
            axis = edge_axis[le]
            if axis == 1:
                g += 1 if i < cx else 0
            elif axis == 2:
                g += (1 if i < cx else 0) + (1 if j < cy else 0)
            side_edge[first + le] = g
            side_sign[first + le] = edge_sign[le]


_EDGE_TABLES = {}


def _structured_edge_tables(shape):
    """Per local edge of a structured cell (``Hexahedron`` or ``Quad``): its axis,
    its low corner, and +1 if it runs low to high (its first corner the low
    one), else -1."""
    if shape not in _EDGE_TABLES:
        table = _HEXAHEDRON_EDGE_CORNERS if shape.DIMENSION == 3 else _QUAD_EDGE_CORNERS
        axis, low, sign = [], [], []
        for le in range(shape.NUM_EDGES):
            a_, b_ = int(table[2 * le]), int(table[2 * le + 1])
            oa, ob = _corner_offset(a_), _corner_offset(b_)
            along = next(d for d in range(3) if oa[d] != ob[d])
            axis.append(along)
            low.append(a_ if oa[along] < ob[along] else b_)
            sign.append(1 if oa[along] < ob[along] else -1)
        _EDGE_TABLES[shape] = tuple(np.array(v, np.int32) for v in (axis, low, sign))
    return _EDGE_TABLES[shape]


@tack.kernel
def _structured_edge_rows(nx, ny, nz, rows):
    # Each point's edges, in order, where its count of earlier edges puts them.
    cx = nx - 1
    cy = ny - 1
    cz = nz - 1
    for p in range(nx * ny * nz):
        i = p % nx
        rest = p // nx
        j = rest % ny
        k = rest // ny
        e = (_before(i, j, k, nx, ny, cx, ny, nz) + _before(i, j, k, nx, ny, nx, cy, nz)
             + _before(i, j, k, nx, ny, nx, ny, cz))
        if i < cx:
            rows[e] = [p, p + 1]
            e += 1
        if j < cy:
            rows[e] = [p, p + nx]
            e += 1
        if k < cz:
            rows[e] = [p, p + nx * ny]


class Edges(_OnItsArrays):
    """The edges of a topology's cells, as global entities.

    ``num_edges``; per edge: ``rows``, its (low, high) point ids, a 2-vector.
    Per (cell, local edge), in the topology's group layout: ``side_edge``
    (the edge id) and ``side_sign`` (+1 if the cell's local edge runs low to
    high, -1 if not). ``groups()`` are the edges (or a subset of them), as one
    ``Line`` group.
    """

    @classmethod
    def _derive(cls, topology):
        if isinstance(topology, StructuredTopology) and topology.dimension >= 2:
            return cls._derive_structured(topology)
        self = cls()
        cell_groups = [g for g in topology.groups() if g.shape.NUM_EDGES]
        starts = np.concatenate([[0], np.cumsum([g.count * g.shape.NUM_EDGES
                                                 for g in cell_groups])]).astype(int)
        shaped = int(starts[-1])
        self.group_starts = {g: int(s) for g, s in zip(cell_groups, starts[:-1])}
        self.id_dtype = idt = topology.id_dtype
        # With polyhedra, their faces' edges follow the shaped cells' entries,
        # indexed like face_points (edge j of a face from its point j to the next),
        # as a polyhedral topology's are (``PolygonEdges``).
        polyhedral = size_of(topology.face_points) if topology.mixed else 0
        total = shaped + polyhedral
        keys = tack.empty((total,), tack.vec(2, idt))
        # The shaped cells' entries and the polyhedral faces' in arrays of their own.
        signs = tack.empty((shaped,), tack.i32)
        face_signs = tack.empty((polyhedral,), tack.i32)
        for group, start in zip(cell_groups, starts[:-1]):
            if group.count:
                _emit_edges(group.view(), int(start), keys, signs)
        if polyhedral:
            _face_edge_keys_at(topology.face_offsets, topology.face_points, keys, face_signs,
                               shaped, topology.num_polyhedral_faces)
        side_edge = tack.empty((shaped,), idt)
        face_edge = tack.empty((polyhedral,), idt)
        if total:
            order, ordered = sorted_key_order(keys, topology.num_points, idt)
            offsets, count = run_offsets(keys, order, ordered)
        else:
            count = 0
        self.num_edges = count
        self.rows = tack.empty((count,), tack.vec(2, idt))
        if count:
            _edges_from_runs(order, offsets, keys, self.rows, side_edge, shaped,
                             face_edge if polyhedral else side_edge, count)
        self.side_edge, self.side_sign = side_edge, signs
        if polyhedral:
            self.face_edge, self.face_edge_sign = face_edge, face_signs
        return self

    @classmethod
    def _derive_structured(cls, topology):
        """A structured grid's edges by arithmetic, one pass over the cells with no
        sort, numbered and signed exactly as the general derivation would."""
        self = cls()
        (group,) = topology.groups()
        nx, ny, nz = topology.point_dims + (1,) * (3 - len(topology.point_dims))
        cx, cy, cz = nx - 1, ny - 1, nz - 1
        total = group.count * group.shape.NUM_EDGES
        self.group_starts = {group: 0}
        self.id_dtype = idt = topology.id_dtype
        self.side_edge = tack.empty((total,), idt)
        self.side_sign = tack.empty((total,), tack.i32)
        axis, low, sign = _structured_edge_tables(group.shape)
        _structured_edges_by_cell(group.view(), nx, ny, nz, tack.array(axis), tack.array(low),
                                  tack.array(sign), self.side_edge, self.side_sign)
        count = cx * ny * nz + nx * cy * nz + nx * ny * cz
        self.num_edges = count
        self.rows = tack.empty((count,), tack.vec(2, idt))
        _structured_edge_rows(nx, ny, nz, self.rows)
        return self

    @on_inputs_device
    def groups(self, subset=None):
        return edge_groups(self, subset)


def edge_groups(edges, subset=None):
    """``edges``' edges (or those in ``subset``, a field of edge ids) as one ``Line``
    ``DomainGroup``."""
    if subset is None:
        n = edges.num_edges
        rows = edges.rows
        edge_ids = CountingArray(n, dtype=edges.id_dtype)        # computed, not stored
    else:
        edge_ids = ids.as_ids(subset, edges.id_dtype)
        n = edge_ids.shape[0]
        rows = _take_vector(edges.rows, edge_ids)
    return [DomainGroup(_Edges, shapes.Line, (rows, edge_ids, n), n, 0)]
