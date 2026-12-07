# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A box set (study, ``study/amr-box-sets``; the prototype for
``docs/design/plans/amr-box-sets.md``, #549): an AMR hierarchy's image boxes as one
dataset, so that filters written for any dataset run over every box at once.

- The cells are every box's cells and the points every box's points, end to end
  in the hierarchy's order (the layout of its joined fields and marks, #458), so
  a box's cell ``c`` is the set's ``cell_start[box] + c``.
- One launch group per box shape: a group's view walks ``(cx, cy, cz * boxes)``,
  the box being ``k // cz`` of the group's list and its own k ``k % cz``. Nothing
  is padded and nothing is searched.
- Not a ``StructuredTopology``: filters take their general paths, through views.
- The positions are implicit: point ``p``'s box is found by a binary search of
  the boxes' point starts, its position from the box's image.
- The fields are the hierarchy's joined arrays, the marks its joined marks.

3D image boxes, one device, one process."""

import numpy as np

import tack
from tack import arrays
from tack.arrays import _Implicit, _metadata
from tack.dataset import ids, shapes
from tack.dataset.topology import _Topology
from tack.dataset.views import DomainGroup

__all__ = ["BoxSetTopology", "box_set"]


class _BoxSetHexahedra:
    """The cells of a group of same-shaped boxes, by ``c = (i, j, k)``, ``k`` running
    through the group's boxes one after another (``k // cz`` the box in the group's
    list ``boxes``, ``k % cz`` its own k)."""

    __tack_iterate__ = ("cx", "cy", "czb")

    def __init__(self, cx, cy, cz, boxes, cell_start, point_start, num_cells):
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.nx = cx + 1
        self.ny = cy + 1
        self.czb = cz * boxes.shape[0]
        self.boxes = boxes
        self.cell_start = cell_start
        self.point_start = point_start
        self.num_cells = num_cells

    @tack.func
    def point_id(self, c, j):
        a, b, d = self._corner(j)
        box = self.boxes[c[2] // self.cz]
        k = c[2] % self.cz
        return self.point_start[box] + (c[0] + a) + ((c[1] + b) + (k + d) * self.ny) * self.nx

    @tack.func
    def entity_id(self, c):
        box = self.boxes[c[2] // self.cz]
        k = c[2] % self.cz
        return self.cell_start[box] + c[0] + self.cx * (c[1] + self.cy * k)

    @tack.func
    def index(self, c):
        return c[0] + self.cx * (c[1] + self.cy * c[2])

    @tack.func
    def point_box(self, c):
        """The box cell ``c`` is in, for reading its corners' positions in place."""
        return self.boxes[c[2] // self.cz]

    @tack.func
    def point_index(self, c, j):
        """Corner ``j``'s (i, j, k) in its cell's box."""
        a, b, d = self._corner(j)
        return [c[0] + a, c[1] + b, c[2] % self.cz + d]


#: log2 of the points in a bucket of ``_BoxSetPoints``' table: 512, fewer than a box
#: of 8^3 cells has (9^3), so a bucket of such boxes spans at most two.
_BUCKET_SHIFT = tack.constant(9)


@tack.device_class
class _BoxSetPoints(_Implicit):
    """Every box's points end to end, each from its box's image: point ``p``'s box from
    a table of each bucket of ``2**_BUCKET_SHIFT`` points' first box (``first``), then
    as many steps as boxes start in the bucket after it (one at most where every box
    has a bucket's points or more, as AMR-Wind's do; a binary search of 15,598 boxes
    for every corner made cell_quality 2.6 times slower); then the box's ``origin +
    (i, j, k) * spacing``, as the box's own ``UniformCoordinates`` gives it."""

    def __init__(self, starts, origin, spacing, dims, first, dtype):
        self.starts = starts
        self.origin = origin
        self.spacing = spacing
        self.dims = dims
        self.first = first
        _metadata(self, int(starts.numpy()[-1]), 3, dtype)

    @tack.func
    def get(self, p):
        b = self.first[p >> _BUCKET_SHIFT]
        while self.starts[b + 1] <= p:
            b += 1
        local = p - self.starts[b]
        nx = self.dims[3 * b]
        ny = self.dims[3 * b + 1]
        i = local % nx
        j = (local // nx) % ny
        k = local // (nx * ny)
        return [self.origin[3 * b] + i * self.spacing[3 * b],
                self.origin[3 * b + 1] + j * self.spacing[3 * b + 1],
                self.origin[3 * b + 2] + k * self.spacing[3 * b + 2]]

    @tack.func
    def get_box_ijk(self, b, at):
        """The point at ``at`` = (i, j, k) of box ``b``: ``get``'s position, with no
        search for the box."""
        return [self.origin[3 * b] + at[0] * self.spacing[3 * b],
                self.origin[3 * b + 1] + at[1] * self.spacing[3 * b + 1],
                self.origin[3 * b + 2] + at[2] * self.spacing[3 * b + 2]]


class BoxSetTopology(_Topology):
    """The cells of an AMR hierarchy's boxes as one topology (the module's
    docstring), one launch group per box shape."""

    reference_cells = True
    _STORED = ("cell_start", "point_start")

    def __init__(self, cells, device):
        """``cells``: each box's cells along each axis, ``(n, 3)``, in the hierarchy's
        order."""
        cells = np.asarray(cells, np.int64)
        counts = np.prod(cells, axis=1)
        points = np.prod(cells + 1, axis=1)
        self.num_cells = int(counts.sum())
        self.num_points = int(points.sum())
        self.id_dtype = ids.choose(None, max(self.num_points, 12 * self.num_cells))
        npt = self.id_dtype.numpy_dtype
        with device:
            self.cell_start = tack.array(np.concatenate([[0], np.cumsum(counts)[:-1]])
                                         .astype(npt), self.id_dtype)
            self.point_start = tack.array(np.concatenate([[0], np.cumsum(points)[:-1]])
                                          .astype(npt), self.id_dtype)
            shapes_of = {}
            for b, shape in enumerate(map(tuple, cells)):
                shapes_of.setdefault(shape, []).append(b)
            self._groups = []
            start = 0
            for (cx, cy, cz), members in sorted(shapes_of.items()):
                boxes = tack.array(np.asarray(members, npt), self.id_dtype)
                count = cx * cy * cz * len(members)
                self._groups.append(DomainGroup(
                    _BoxSetHexahedra, shapes.Hexahedron,
                    (int(cx), int(cy), int(cz), boxes, self.cell_start, self.point_start,
                     count), count, start))
                start += count
        self._found_device = getattr(device, "_backend", device)

    def groups(self):
        return self._groups

    def point_grids(self):
        """Its points as grids whose cells around a point are found by arithmetic: one
        a box shape, ``(cx, cy, cz, nx, ny, nz, boxes, cell_start, point_start)``, a box's points
        all its own."""
        return [(g.args[0], g.args[1], g.args[2], g.args[0] + 1, g.args[1] + 1, g.args[2] + 1,
                 g.args[3], self.cell_start, self.point_start) for g in self._groups]


def box_set(amr, fields=None):
    """``amr``'s boxes as one ``DataSet`` over a ``BoxSetTopology``: their cell and
    point fields (``fields``, all by default) and marks joined, positions implicit.
    3D image boxes, one device."""
    from tack.arrays import UniformCoordinates
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.ghosts import Ghosts
    from tack.dataset.spaces import H1, Constant

    boxes = [box for _, box in amr]
    if amr.dimension != 3 or not all(type(b.geometry.values) is UniformCoordinates
                                     for b in boxes):
        raise NotImplementedError("the study's box set takes 3D image boxes")
    first = boxes[0]
    dtype = first.dtype
    cells = np.array([[d - 1 for d in b.topology.point_dims] for b in boxes], np.int64)
    rows = np.array([(c.ox, c.oy, c.oz, c.sx, c.sy, c.sz, *c.dims)
                     for c in (b.geometry.values for b in boxes)], np.float64)
    with first.device:
        topology = BoxSetTopology(cells, first.device)
        starts = np.concatenate([[0], np.cumsum(np.prod(cells + 1, axis=1))]).astype(np.int64)
        # Each bucket's first box: the last box starting at or before the bucket.
        buckets = (int(starts[-1]) >> int(_BUCKET_SHIFT)) + 1
        bucket_box = np.searchsorted(starts, np.arange(buckets, dtype=np.int64) << int(_BUCKET_SHIFT),
                                     side="right") - 1
        positions = _BoxSetPoints(
            tack.array(starts, tack.i64),
            tack.array(rows[:, 0:3].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 3:6].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 6:9].reshape(-1).astype(np.int64), tack.i64),
            tack.array(bucket_box.astype(np.int64), tack.i64), dtype)
        data = DataSet(topology, positions, dtype=dtype, **first._frame())
        names = list(first.fields) if fields is None else list(fields)
        for name in names:
            space = first.fields[name].space
            values = arrays._joined([b.fields[name].values for b in boxes])
            target = Constant(data) if isinstance(space, Constant) else H1(data)
            data.fields[name] = Field(target, values, first.fields[name].unit)
        data.ghosts = Ghosts(cells=arrays._joined([b.ghosts.cells for b in boxes]),
                             points=arrays._joined([b.ghosts.points for b in boxes]))
    return data


# -- A group of same-shaped boxes stacked into one structured grid -------------------

#: ``Ghosts.HIDDENCELL``, for the layers of cells between stacked boxes.
_HIDDEN = tack.constant(32, tack.u8)


@tack.device_class
class _StackedPoints(_Implicit):
    """The points of a group of same-shaped boxes stacked along z into one grid of
    ``(nx, ny, nz * boxes)`` points, each from its own box's image: point (i, j, kb)
    is point (i, j, kb % nz) of box ``boxes[kb // nz]``, at its image's ``origin + (i,
    j, k) * spacing``, as the box's ``UniformCoordinates`` gives it."""

    def __init__(self, boxes, origin, spacing, nx, ny, nz, dtype):
        self.boxes = boxes
        self.origin = origin
        self.spacing = spacing
        self.nx, self.ny, self.nz = nx, ny, nz
        self.point_dims = (nx, ny, nz * boxes.shape[0])
        _metadata(self, nx * ny * nz * boxes.shape[0], 3, dtype)

    @tack.func
    def get_ijk(self, at):
        b = self.boxes[at[2] // self.nz]
        k = at[2] % self.nz
        return [self.origin[3 * b] + at[0] * self.spacing[3 * b],
                self.origin[3 * b + 1] + at[1] * self.spacing[3 * b + 1],
                self.origin[3 * b + 2] + k * self.spacing[3 * b + 2]]

    @tack.func
    def get(self, p):
        i = p % self.nx
        rest = p // self.nx
        return self.get_ijk([i, rest % self.ny, rest // self.ny])


@tack.kernel
def _stacked_points(values, boxes, point_start, per_box, out):
    # A point field in the stacked order: the group's boxes' points one box after
    # another (each box's points are its own, x fastest).
    for t in range(out.shape[0]):
        out[t] = values[point_start[boxes[t // per_box]] + t % per_box]


@tack.kernel
def _stacked_cells(values, boxes, cell_start, layer, cz, zero, out):
    # A cell field (or the marks) in the stacked order: each box's cells, then a
    # layer of cells between it and the next box, which take ``zero`` (hidden, for
    # the marks).
    for t in range(out.shape[0]):
        level = t // layer
        q = level // (cz + 1)
        k = level % (cz + 1)
        if k == cz:
            out[t] = zero
        else:
            out[t] = values[cell_start[boxes[q]] + k * layer + t % layer]


def _box_bounds(topology, positions):
    """Each box's least and greatest corner, ``(n, 3)`` host arrays each, from its
    image's origin, spacing and cells; kept on the topology."""
    if "_bounds" not in topology.__dict__:
        origin = positions.origin.numpy().reshape(-1, 3).astype(np.float64)
        spacing = positions.spacing.numpy().reshape(-1, 3).astype(np.float64)
        dims = positions.dims.numpy().reshape(-1, 3).astype(np.float64)
        far = origin + (dims - 1) * spacing
        topology._bounds = (np.minimum(origin, far), np.maximum(origin, far))
    return topology._bounds


def plane_boxes(data, plane, values):
    """Which boxes of the box set ``data`` a plane (``implicit.Plane``) at signed
    distances ``values`` can cut: a box whose corners' distances all lie on one side
    of every value makes nothing. A host mask over the boxes."""
    lo, hi = _box_bounds(data.topology, data.geometry.values)
    if any(data.origin):
        plane = plane._relative_to(data.origin)
    normal = np.array([plane.nx, plane.ny, plane.nz])
    origin = np.array([plane.ox, plane.oy, plane.oz])
    corners = np.stack([np.where(np.array([(c >> a) & 1 for a in range(3)], bool), hi, lo)
                        for c in range(8)])                     # (8, n, 3)
    distance = (corners - origin) @ normal                      # (8, n)
    low, high = distance.min(axis=0), distance.max(axis=0)
    slack = 1e-9 * max(float(np.abs(hi - lo).max()), 1.0)
    keep = np.zeros(len(low), bool)
    for v in np.atleast_1d(np.asarray(values, np.float64)):
        keep |= (low - slack <= v) & (v <= high + slack)
    return keep


def stacked(data, fields=None, keep=None):
    """The box set ``data``'s groups, each a structured grid of its boxes stacked along
    z, the layers of cells between boxes hidden (``Ghosts.HIDDENCELL``), so filters'
    structured paths -- flying edges -- run on each: ``[DataSet]``, a group each, its
    point and cell fields (``fields``, all by default) and cell marks in the stacked
    order. Filters that leave hidden cells out give each box's own result. ``keep``,
    a host mask over the boxes, leaves the others out (a group with none, whole).
    """
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.ghosts import Ghosts
    from tack.dataset.spaces import H1, Constant
    from tack.dataset.topology import StructuredTopology

    topology = data.topology
    positions = data.geometry.values
    names = list(data.fields) if fields is None else list(fields)
    marks = data.ghosts.cells if data.ghosts is not None else None
    out = []
    with data.device:
        for group in topology.groups():
            cx, cy, cz, boxes = group.args[0], group.args[1], group.args[2], group.args[3]
            if keep is not None:
                members = boxes.numpy()
                members = members[keep[members]]
                if not len(members):
                    continue
                boxes = tack.array(members.astype(boxes.dtype.numpy_dtype), boxes.dtype)
            nb = int(boxes.shape[0])
            nx, ny, nz = cx + 1, cy + 1, cz + 1
            grid = StructuredTopology((nx, ny, nz * nb), id_dtype=topology.id_dtype)
            points = _StackedPoints(boxes, positions.origin, positions.spacing, nx, ny, nz,
                                    data.dtype)
            piece = DataSet(grid, Field(H1(grid), points, data.unit), dtype=data.dtype,
                            **data._frame())
            layer = cx * cy
            for name in names:
                field = data.fields[name]
                values = arrays.materialize(field.values)
                if isinstance(field.space, Constant):
                    stacked_values = tack.empty((grid.num_cells,), values.dtype)
                    _stacked_cells(values, boxes, topology.cell_start, layer, cz, 0,
                                   stacked_values)
                    piece.fields[name] = Field(Constant(piece), stacked_values, field.unit)
                else:
                    stacked_values = tack.empty((grid.num_points,), values.dtype)
                    _stacked_points(values, boxes, topology.point_start, nx * ny * nz,
                                    stacked_values)
                    piece.fields[name] = Field(H1(piece), stacked_values, field.unit)
            cell_marks = tack.empty((grid.num_cells,), tack.u8)
            if marks is not None:
                _stacked_cells(marks, boxes, topology.cell_start, layer, cz, _HIDDEN, cell_marks)
            else:
                _hidden_layers(boxes, layer, cz, cell_marks)
            piece.ghosts = Ghosts(cells=cell_marks)
            out.append(piece)
    return out


@tack.kernel
def _hidden_layers(boxes, layer, cz, out):
    for t in range(out.shape[0]):
        out[t] = _HIDDEN if (t // layer) % (cz + 1) == cz else tack.u8(0)


@tack.kernel
def _shifted(rows, base, out, at):
    for t in range(rows.shape[0]):
        out[at + t] = rows[t] + base


def appended(pieces):
    """Unstructured datasets of one cell shape end to end as one: their points, cells
    and the fields every piece has, numbered piece after piece; no point merged."""
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1, Constant
    from tack.dataset.topology import UnstructuredTopology, uniform_cells

    given = list(pieces)
    pieces = [p for p in given if p.num_cells]
    if not pieces:
        return given[0] if given else None          # empty, but a dataset
    first = pieces[0]
    shape = int(first.topology.groups()[0].shape.ID)
    per_cell = int(first.topology.groups()[0].shape.NUM_POINTS)
    num_points = sum(p.num_points for p in pieces)
    num_cells = sum(p.num_cells for p in pieces)
    idt = ids.choose(None, max(num_points, per_cell * num_cells))
    with first.device:
        rows = tack.empty((num_cells * per_cell,), idt)
        at, base = 0, 0
        for p in pieces:
            connectivity = arrays.materialize(p.topology.connectivity)
            _shifted(connectivity, base, rows, at)
            at += int(connectivity.shape[0])
            base += p.num_points
        types, offsets = uniform_cells(shape, num_cells, idt)
        topology = UnstructuredTopology(types, offsets, rows, num_points=num_points)
        positions = tack.concat([arrays.materialize(p.geometry.values) for p in pieces])
        out = DataSet(topology, positions, dtype=first.dtype, **first._frame())
        for name, field in first.fields.items():
            if all(name in p.fields for p in pieces):
                values = tack.concat([arrays.materialize(p.fields[name].values) for p in pieces])
                space = Constant(out) if isinstance(field.space, Constant) else H1(out)
                out.fields[name] = Field(space, values, field.unit)
    return out


def by_groups(algorithm, data, *args, fields=None, keep=None, **kwargs):
    """``algorithm`` (``contour``, ``slice``) of the box set ``data``, run on each of its
    groups stacked into one structured grid (`stacked`), so it takes its structured
    path; the groups' results appended (`appended`). ``keep``, a host mask over the
    boxes, leaves out those that can make nothing."""
    if keep is not None and not keep.any():
        keep = keep.copy()
        keep[0] = True              # one box, which makes nothing: an empty result
    return appended([algorithm(piece, *args, fields=fields, **kwargs)
                     for piece in stacked(data, keep=keep)])
