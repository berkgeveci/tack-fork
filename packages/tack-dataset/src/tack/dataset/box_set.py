# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A box set: an AMR hierarchy's image boxes as one dataset, so that a filter written
for any dataset runs over every box at once (``docs/design/plans/amr-box-sets.md``,
D1 and D2).

- **Cells and points** are every box's, end to end in the hierarchy's order -- the
  layout of its joined fields and marks (``tack.arrays._joined``) -- so a box's cell
  ``c`` is the set's cell ``cell_start[box] + c``, and its points likewise. Points on
  faces boxes share are each box's own, as they are box by box.
- **One launch group per box shape.** A group's view walks ``(cx, cy, cz * boxes)``
  (2D: ``(cx, cy * boxes)``): the box is ``boxes[k // cz]`` of the group's list, its
  own ``k`` is ``k % cz``. Nothing is padded and nothing is searched.
- **Not a structured topology**, so filters take their general paths, through views.
- **Positions are implicit** (``_BoxSetPoints``), each box's from its image: a cell's
  corners are read in its own box (``_BoxPointAddress``), a point by its id through a
  table of buckets of points (as many as the smallest box has, rounded down to a power
  of two), each holding the first box that starts in it.
- **Fields are the hierarchy's joined arrays, the marks its joined marks**, so refined
  and hidden cells are masked as they are in each box. A field's join is a view where
  the boxes' values are views of one buffer; where each box holds its own array, a
  table of their addresses (``_BoxTable``, ``docs/design/plans/box-set-tables.md``):
  the views read a cell's value, or a corner's, in its box by its index there
  (``cell_box_index``, ``point_box_index``), with no copy; only on a device whose
  kernels read no tables (Warp), or for implicit values, a copy.

Image boxes of 2 or 3 dimensions on one device. Over MPI ranks a rank's box set
holds its own boxes (D9). ``AMRDataSet.box_set`` makes one; the filters that take a
hierarchy (``FILTERS``) run over it."""

import numpy as np

import tack
from tack import arrays
from tack.arrays import _Implicit, _metadata
from tack.dataset import ids, shapes
from tack.dataset.topology import _Fixed, _sealed, _Topology
from tack.dataset.views import DomainGroup

__all__ = ["FILTERS", "BoxSetTopology", "box_set"]

#: The filters that take an ``AMRDataSet``, running over its box set or, for the
#: hierarchy-aware ones, its own way; each on the list with a test that it gives what
#: it gives box by box (D5). Any other filter refuses a hierarchy by name.
FILTERS = ("advect", "average_down", "cell_centers", "cell_geometry", "cell_quality",
           "clip", "connected_components", "contour", "cross", "divergence", "dot",
           "entropy", "extract_cells", "extract_geometry", "extract_points",
           "extract_surface", "face_centers", "face_geometry", "finite_differences",
           "flow_quantities", "ghost_cells", "gradients", "implicit_values",
           "integrate", "isovolume", "log_values", "magnitude", "mask", "mask_points",
           "net_flux", "perot", "point_elevation", "probe", "project", "slice",
           "slice_plane", "statistics", "streamlines", "subdivide", "tetrahedralize",
           "threshold", "update_ghosts", "upwind_flux",
           "values_at_centers", "voxelize")


class _BoxSetQuads:
    """The cells of a group of same-shaped 2D boxes, by ``c = (i, j)``, ``j`` running
    through the group's boxes one after another (``j // cy`` the box in the group's
    list ``boxes``, ``j % cy`` its own j)."""

    __tack_iterate__ = ("cx", "cyb")

    def __init__(self, cx, cy, cz, boxes, cell_start, point_start, num_cells):
        self.cx = cx
        self.cy = cy
        self.nx = cx + 1
        self.cyb = cy * boxes.shape[0]
        self.boxes = boxes
        self.cell_start = cell_start
        self.point_start = point_start
        self.num_cells = num_cells

    @tack.func
    def point_id(self, c, j):
        a, b = self._corner(j)
        box = self.boxes[c[1] // self.cy]
        return self.point_start[box] + (c[0] + a) + (c[1] % self.cy + b) * self.nx

    @tack.func
    def entity_id(self, c):
        box = self.boxes[c[1] // self.cy]
        return self.cell_start[box] + c[0] + self.cx * (c[1] % self.cy)

    @tack.func
    def index(self, c):
        return c[0] + self.cx * c[1]

    @tack.func
    def point_box(self, c):
        """The box cell ``c`` is in, whose image gives its corners' positions."""
        return self.boxes[c[1] // self.cy]

    @tack.func
    def point_index(self, c, j):
        """Corner ``j``'s (i, j, k) in its cell's box."""
        a, b = self._corner(j)
        return [c[0] + a, c[1] % self.cy + b, 0]

    @tack.func
    def cell_box_index(self, c):
        """Cell ``c``'s index in its box, where a box's own array of cell values
        holds its value (`_BoxTable.get_box`)."""
        return c[0] + self.cx * (c[1] % self.cy)

    @tack.func
    def cell_box_ijk(self, c):
        """Cell ``c``'s (i, j, k) in its box (`_BoxGridTable.get_box_at`)."""
        return [c[0], c[1] % self.cy, 0]

    @tack.func
    def point_box_index(self, c, j):
        """Corner ``j``'s index in its cell's box, where a box's own array of point
        values holds its value."""
        a, b = self._corner(j)
        return (c[0] + a) + (c[1] % self.cy + b) * self.nx


class _BoxSetHexahedra:
    """The cells of a group of same-shaped 3D boxes, by ``c = (i, j, k)``, ``k`` running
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
        """The box cell ``c`` is in, whose image gives its corners' positions."""
        return self.boxes[c[2] // self.cz]

    @tack.func
    def point_index(self, c, j):
        """Corner ``j``'s (i, j, k) in its cell's box."""
        a, b, d = self._corner(j)
        return [c[0] + a, c[1] + b, c[2] % self.cz + d]

    @tack.func
    def cell_box_index(self, c):
        """Cell ``c``'s index in its box, where a box's own array of cell values
        holds its value (`_BoxTable.get_box`)."""
        return c[0] + self.cx * (c[1] + self.cy * (c[2] % self.cz))

    @tack.func
    def cell_box_ijk(self, c):
        """Cell ``c``'s (i, j, k) in its box (`_BoxGridTable.get_box_at`)."""
        return [c[0], c[1], c[2] % self.cz]

    @tack.func
    def point_box_index(self, c, j):
        """Corner ``j``'s index in its cell's box, where a box's own array of point
        values holds its value."""
        a, b, d = self._corner(j)
        return (c[0] + a) + ((c[1] + b) + (c[2] % self.cz + d) * self.ny) * self.nx


#: log2 of the fewest points in a bucket of ``_BoxSetPoints``' table: a box set of
#: boxes smaller than that steps through several boxes a lookup, rather than have a
#: table entry for every few points.
_LEAST_BUCKET_SHIFT = 4


def _bucket_shift(starts):
    """log2 of the points in a bucket of the table of boxes starting at ``starts``
    (then the total): the largest power of two no larger than the smallest box's
    count, so a bucket spans at most two boxes and a lookup steps at most once (at
    least ``2**_LEAST_BUCKET_SHIFT``)."""
    counts = np.diff(np.asarray(starts, np.int64))
    least = int(counts.min()) if len(counts) else 1
    return max(_LEAST_BUCKET_SHIFT, least.bit_length() - 1)


@tack.device_class
class _BoxSetPoints(_Implicit):
    """Every box's points end to end, each from its box's image.

    Point ``p``'s box comes from a table of each bucket of ``2**shift`` points'
    first box (``first``), then as many steps as boxes start in the bucket after it:
    one at most, since a bucket has no more points than the smallest box
    (``_bucket_shift``), unless the boxes have fewer than 16. (A binary search of
    AMR-Wind's 15,598 boxes for every corner made ``cell_quality`` 2.6 times
    slower.) The position is then the box's ``origin +
    (i, j, k) * spacing``, as the box's own ``UniformCoordinates`` gives it. A cell's
    corners need no search: ``get_box_ijk`` reads (i, j, k) of a box it is told."""

    #: Every cell an axis-aligned box, as an image's: what a filter's shortcut for
    #: images may take (project's corner means, for one).
    AXIS_ALIGNED = True

    def __init__(self, starts, origin, spacing, dims, first, shift, dtype):
        self.starts = starts
        self.shift = shift
        self.origin = origin
        self.spacing = spacing
        self.dims = dims
        self.first = first
        _metadata(self, int(starts.numpy()[-1]), 3, dtype)

    @tack.func
    def get_box_ijk(self, b, at):
        """The point at ``at`` = (i, j, k) of box ``b``."""
        return [self.origin[3 * b] + at[0] * self.spacing[3 * b],
                self.origin[3 * b + 1] + at[1] * self.spacing[3 * b + 1],
                self.origin[3 * b + 2] + at[2] * self.spacing[3 * b + 2]]

    @tack.func
    def box_of(self, p):
        b = self.first[p >> self.shift]
        while self.starts[b + 1] <= p:
            b += 1
        return b

    @tack.func
    def get(self, p):
        b = self.box_of(p)
        local = p - self.starts[b]
        nx = self.dims[3 * b]
        ny = self.dims[3 * b + 1]
        i = local % nx
        j = (local // nx) % ny
        k = local // (nx * ny)
        return self.get_box_ijk(b, [i, j, k])


@tack.device_class
class _BoxValues(_Implicit):
    """One value a box, read at each of its cells (or points): entity ``e``'s box by a
    table of buckets of ``2**shift`` entities (``_buckets``), as ``_BoxSetPoints``
    finds a point's. Each box's level, as a cell field, without a value stored a
    cell."""

    def __init__(self, starts, values, first, shift, dtype):
        self.starts = starts
        self.values = values
        self.first = first
        self.shift = shift
        _metadata(self, int(starts.numpy()[-1]), None, dtype)

    @tack.func
    def get(self, e):
        b = self.first[e >> self.shift]
        while self.starts[b + 1] <= e:
            b += 1
        return self.values[b]


@tack.device_class
class _BoxTable(_Implicit):
    """Each box's own array of a field, read where it is through an ``ArrayTable``
    (``docs/design/plans/box-set-tables.md``, D3 and D6): what the box set holds where
    the boxes' values are separate arrays, rather than joining them by a copy.

    By the box and the entity's index in it (``get_box``), as the box set's views read
    a cell's value or a corner's (``_BoxCellValue``, ``_BoxTablePointAddress``), it is
    one load through the table. By a global id (``get``), the box is found first by
    the table of buckets ``_BoxSetPoints`` uses. ``STORED_READ``: it reads as cheaply
    as a stored array, so ``arrays.materialize`` passes it through, uncopied."""

    STORED_READ = True

    def __init__(self, table, starts, first, shift, size):
        self.table = table
        self.starts = starts
        self.first = first
        self.shift = shift
        element = table.element_dtype
        width = element.shape[0] if getattr(element, "shape", ()) else None
        _metadata(self, size, width, element.scalar_dtype if width else element)

    @tack.func
    def box_of(self, e):
        b = self.first[e >> self.shift]
        while self.starts[b + 1] <= e:
            b += 1
        return b

    @tack.func
    def get(self, e):
        b = self.box_of(e)
        return self.table[b, e - self.starts[b]]

    @tack.func
    def get_box(self, b, k):
        """Value ``k`` of box ``b``'s own array."""
        return self.table[b, k]

    @tack.func
    def get_cell(self, b, i, j, k, nx, ny):
        """Value ``(i, j, k)`` of box ``b``, a grid of ``nx * ny`` a layer (`by_box`)."""
        return self.table[b, i + nx * (j + ny * k)]


@tack.device_class
class _BoxGridTable(_BoxTable):
    """A `_BoxTable` of windows of the boxes' grown arrays (``tack.arrays.Window``, an
    AMReX FAB's own cells inside its ghost layers): also read by the entity's (i, j,
    k) in its box (``get_box_at``), as the box set's views know it, with no division
    (``docs/design/plans/box-set-tables.md``, D4)."""

    @tack.func
    def get_box_at(self, b, at):
        return self.table[b, at[0], at[1], at[2]]

    @tack.func
    def get_cell(self, b, i, j, k, nx, ny):
        return self.table[b, i, j, k]          # the window's own (i, j, k): no division


def _box_table(values, starts):
    """``values`` (each box's, in the box set's order) read in place through a table
    (`_BoxTable`, or `_BoxGridTable` for windows of grown arrays), with ``starts``
    each box's first entity then the total; or None where a table cannot read them
    (other implicit arrays, components not evenly spaced, a device whose kernels read
    no tables), and the box set joins them. Each box's values may be a stored array,
    a ``tack.arrays.Window`` of one (a FAB: the box's own cells inside its grown
    array) or ``tack.arrays.Components`` of such (a FAB's components, slowest)."""
    starts = np.asarray(starts, np.int64)
    if not values or not all(arrays.size_of(v) == n
                             for v, n in zip(values, np.diff(starts))):
        return None
    try:
        table = tack.ArrayTable(values)
    except (TypeError, ValueError, NotImplementedError):
        return None
    shift = _bucket_shift(starts)
    kind = _BoxGridTable if table._table_element[2] else _BoxTable
    with table.device:
        return kind(table, tack.array(starts, tack.i64),
                    tack.array(_buckets(starts, shift), tack.i64), shift, int(starts[-1]))


@tack.device_class
class _ByStart:
    """A box set's values in one array, the boxes end to end, read as a table of them
    is (``get_box``): value ``k`` of box ``b`` at ``starts[b] + k``. So one kernel
    reads by box whether the boxes' values are joined or each its own (`by_box`)."""

    def __init__(self, values, starts):
        self.values = values
        self.starts = starts

    @tack.func
    def get_box(self, b, k):
        return self.values[self.starts[b] + k]

    @tack.func
    def get_cell(self, b, i, j, k, nx, ny):
        return self.values[self.starts[b] + i + nx * (j + ny * k)]


def by_box(values, starts):
    """``values`` read by box and index (``get_box``) or by box and (i, j, k)
    (``get_cell``, given the box's layer of ``nx * ny``): a table of the boxes' own
    arrays as it is (a table of windows reading ``(i, j, k)`` with no division), else
    the array (materialized) with ``starts``, each box's first id."""
    if isinstance(values, _BoxTable):
        return values
    return _ByStart(arrays.materialize(values), starts)


@tack.kernel
def _point_levels(indices, positions, levels, out, count):
    for i in range(count):
        out[i] = levels[positions.box_of(indices[i])]


def levels_at_points(data, indices):
    """Label selected vertices using the box set's point lookup and existing level table."""
    count = indices.shape[0]
    out = tack.empty((count,), tack.i32, device=data.device)
    if count:
        # The generated cell field stores one value per box.
        cell_levels = data.fields["level"].values
        _point_levels(indices, data.geometry.values, cell_levels.values, out, count)
    return out


def _buckets(starts, shift):
    """Each bucket of ``2**shift`` entities' first box, for entities numbered by
    ``starts`` (each box's first, then the total); ``shift`` from ``_bucket_shift``."""
    count = (int(starts[-1]) >> shift) + 1
    first = np.searchsorted(starts, np.arange(count, dtype=np.int64) << shift,
                            side="right") - 1
    return np.maximum(first, 0).astype(np.int64)


class BoxSetTopology(_Topology):
    """Holds the cells of an AMR hierarchy's boxes as one topology, one launch group per box shape.

    The module's docstring describes the layout.

    Parameters
    ----------
    cells : numpy.ndarray
        Each box's cells along each axis, ``(n, 3)`` in the hierarchy's order
        (a 2D box's third is 1).
    dimension : int
        The boxes' dimension, 2 or 3.
    device : tack.Device
        Device of the topology.

    Raises
    ------
    ValueError
        If ``dimension`` is not 2 or 3.
    """

    reference_cells = True
    _STORED = ("cell_start", "point_start")

    box_cells = _Fixed("Each box's cells along each axis, ``(n, 3)``.")
    cell_start = _Fixed("Each box's first cell id.")
    point_start = _Fixed("Each box's first point id.")

    def __init__(self, cells, dimension, device):
        # Its own copy, read-only: the boxes' dimensions are the structure the starts
        # and groups were made from, which neither the caller nor a reader may change.
        cells = np.array(cells, np.int64).reshape(-1, 3)
        cells.setflags(write=False)
        if dimension not in (2, 3):
            raise ValueError(f"a box set's boxes have 2 or 3 dimensions, not {dimension}")
        self._dimension = int(dimension)
        live = np.arange(3) < dimension
        counts = np.prod(cells, axis=1)
        points = np.prod(np.where(live, cells + 1, 1), axis=1)
        self._box_cells = cells
        self._num_cells = int(counts.sum())
        self._num_points = int(points.sum())
        self._id_dtype = ids.choose(None, max(self.num_points, 12 * self.num_cells, 1))
        npt = self.id_dtype.numpy_dtype
        kind = _BoxSetHexahedra if dimension == 3 else _BoxSetQuads
        shape = shapes.Hexahedron if dimension == 3 else shapes.Quad
        with device:
            self._cell_start = tack.array(np.concatenate([[0], np.cumsum(counts)[:-1]])
                                          .astype(npt), self.id_dtype)
            self._point_start = tack.array(np.concatenate([[0], np.cumsum(points)[:-1]])
                                           .astype(npt), self.id_dtype)
            by_shape = {}
            for b, box in enumerate(map(tuple, cells)):
                by_shape.setdefault(box, []).append(b)
            self._groups = []
            start = 0
            for (cx, cy, cz), members in sorted(by_shape.items()):
                boxes = tack.array(np.asarray(members, npt), self.id_dtype)
                count = cx * cy * cz * len(members)
                self._groups.append(DomainGroup(
                    kind, shape, (int(cx), int(cy), int(cz), boxes, self.cell_start,
                                  self.point_start, count), count, start))
                start += count
        # Its arrays are its own, made here: sealed, the structure of the boxes.
        _sealed((self._cell_start, self._point_start, self._groups))
        self._found_device = getattr(device, "_backend", device)

    @property
    def dimension(self):
        """Gives the boxes' dimension, 2 or 3, which a rank without boxes keeps too."""
        return self._dimension

    def point_grids(self):
        """Gives its points as grids in which the cells around a point are its neighbours by index.

        ``project`` and ``gradients`` at points read them, as they read a
        ``StructuredTopology``'s.

        Returns
        -------
        tuple
            One grid a box shape, ``(cx, cy, cz, nx, ny, nz, boxes, cell_start,
            point_start)``, a box's points all its own (a 2D box one point layer,
            its cells one).
        """
        three = self._dimension == 3
        return [(g.args[0], g.args[1], g.args[2], g.args[0] + 1, g.args[1] + 1,
                 g.args[2] + 1 if three else 1, g.args[3], self.cell_start, self.point_start)
                for g in self._groups]

    def groups(self):
        return self._groups

    def faces(self):
        """Gives its faces, numbered by index: each box's own (``_box_faces``).

        Returns
        -------
        BoxSetFaces
            The faces' count, each box's first face, and the tables of any mesh's
            faces (``rows``, ``kinds``, ``sides``, ``groups()``, ``boundary()``),
            implicit arrays computed from a face's number; a cell's faces come from
            its index, and their normals, areas and centres from its box's image.
        """
        if self._faces is None:
            from tack.dataset._box_faces import BoxSetFaces

            self._faces = BoxSetFaces(self)
        return self._faces


def _image_rows(boxes, dimension):
    """Each box's image ``(origin, spacing, point dims)`` and cells, or ``None`` where
    one is not an axis-aligned image."""
    from tack.arrays import UniformCoordinates
    from tack.dataset.spaces import H1

    rows, cells = [], []
    for box in boxes:
        c = box.geometry.values
        if (type(c) is not UniformCoordinates or c.ORIENTED
                or not isinstance(box.geometry.space, H1) or box.geometry.space.order != 1):
            return None
        rows.append((c.ox, c.oy, c.oz, c.sx, c.sy, c.sz, *c.dims))
        dims = list(box.topology.point_dims) + [1] * (3 - len(box.topology.point_dims))
        cells.append([max(d - 1, 1) if a < dimension else 1 for a, d in enumerate(dims)])
    return np.asarray(rows, np.float64).reshape(-1, 9), np.asarray(cells, np.int64)


def _kind(field):
    """``"cells"`` or ``"points"`` for a field a box set carries, else None."""
    from tack.dataset.spaces import H1, Constant, Values

    space = field.space
    if isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells"):
        return "cells"
    if (isinstance(space, H1) and space.order == 1) or (
            isinstance(space, Values) and space.on == "points"):
        return "points"
    return None


def _schema(box):
    """What a box set needs to make a field it has no values of (a rank without boxes),
    as plain data another rank can be sent (no space, whose key a field of a shared
    name would be keyed by): per field it carries, ``(name, place, element type, width,
    unit, Values' place or None)``, in the box's order."""
    from tack.dataset.spaces import Values

    out = []
    for name, field in box.fields.entries():
        kind = _kind(field)
        if kind is not None:
            values = field.values
            out.append((name, kind, arrays.dtype_of(values), arrays.width_of(values),
                        field.unit,
                        field.space.on if isinstance(field.space, Values) else None))
    return out


def _parts(amr, level=None):
    """``(topology, positions, frame, element type, device, fields)`` of ``amr``'s box
    set (of one ``level``, or all), made once and kept on it: collective, every rank
    checking its boxes are images on one device, and saying what its fields are, for a
    rank without boxes."""
    from tack.dataset.amr import _box_device

    kept = amr.__dict__.setdefault("_box_set_parts", {})
    if level in kept:
        return kept[level]
    if level is not None and not 0 <= level < amr.num_levels:
        raise ValueError(f"the hierarchy has levels 0 to {amr.num_levels - 1}, not {level}")
    placed = [(lv, box) for lv, box in amr if level is None or lv == level]
    boxes = [box for _, box in placed]
    found = _image_rows(boxes, amr.dimension) if boxes else (np.zeros((0, 9)),
                                                             np.zeros((0, 3), np.int64))
    devices = {_box_device(box) for box in boxes}
    mine = None if not boxes else (found is not None and len(devices) == 1,
                                   boxes[0].dtype, boxes[0]._frame(), _schema(boxes[0]))
    every = [m for m in amr.world._allgather(mine) if m is not None]
    if not all(m[0] for m in every):
        raise NotImplementedError(
            "a box set takes a hierarchy of axis-aligned image boxes, a rank's on one "
            "device: run the filter on each box instead (for level, box in amr)")
    dtype, frame, schema = ((every[0][1], every[0][2], every[0][3]) if every
                            else (tack.get_default_float(), {}, []))
    rows, cells = found
    if boxes:
        # Each box's corner in the set's frame (the first rank's first box's origin),
        # in double precision before the cast: a box may have an origin of its own.
        rows = rows.copy()
        rows[:, 0:3] += (np.asarray([box.origin for box in boxes], np.float64)
                         - np.asarray(frame["origin"], np.float64))
    if boxes:
        device = devices.pop()
        device = device if isinstance(device, tack.Device) else tack.device(device)
    else:
        # A rank without boxes makes its empty set where its filters will allocate.
        from tack.runtime.dispatch import as_device, get_backend

        device = as_device(get_backend())
    with device:
        topology = BoxSetTopology(cells, amr.dimension, device)
        live = np.arange(3) < amr.dimension
        points = np.prod(np.where(live, cells + 1, 1), axis=1)
        starts = np.concatenate([[0], np.cumsum(points)]).astype(np.int64)
        shift = _bucket_shift(starts)
        first = _buckets(starts, shift)
        topology.box_levels = np.asarray([lv for lv, _ in placed], np.int64)
        # Each box's stored lower corner in its level (cells), as the boxes are placed:
        # its grown extent's where it has ghost layers, which its stored cells start at.
        firsts = {lv: amr._first[lv] for lv in range(amr.num_levels)}
        seen = dict.fromkeys(range(amr.num_levels), 0)
        lows = []
        for lv, _ in placed:
            lows.append(amr._extents[lv][firsts[lv] + seen[lv]][0])
            seen[lv] += 1
        topology.box_lo = np.asarray(lows, np.int64).reshape(-1, 3)
        positions = _BoxSetPoints(
            tack.array(starts, tack.i64),
            tack.array(rows[:, 0:3].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 3:6].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 6:9].reshape(-1).astype(np.int64), tack.i64),
            tack.array(first, tack.i64), shift, dtype)
        # get_box_ijk takes indices in this layout. A DataSet can pair the same
        # point array with another topology of equal size and different boxes.
        positions._box_cells = topology.box_cells
        # Axis-normal fluxes and cuboid Perot averages assume positive live spacings.
        if np.all(rows[:, 3:3 + amr.dimension] > 0):
            positions._positive_spacing = arrays._revision(positions.spacing)
    kept[level] = (topology, positions, frame, dtype, device, schema)
    return kept[level]


@tack.kernel
def _without_bits(marks, keep, out):
    for i in range(marks.shape[0]):
        out[i] = marks[i] & keep


def _cleared(marks, bits):
    """``marks`` (u8) without ``bits``: a new array, or ``marks`` itself if None."""
    if marks is None:
        return None
    out = tack.empty((arrays.size_of(marks),), tack.u8)
    if arrays.size_of(marks):
        _without_bits(arrays.materialize(marks), 255 & ~int(bits), out)
    return out


def _joined_and_stamp(values, given=None, starts=None):
    """Join stored arrays and remember the revisions of a copy and its sources: a view
    where they are views of one buffer, a table where they are separate arrays a table
    reads (``starts``, each box's first entity then the total; `_box_table`), else a
    copy. A view and a table see writes into the boxes' values (stamp None)."""
    view = arrays._joined_view(values)
    if view is not None:
        return view, None
    if starts is not None:
        table = _box_table(values, starts)
        if table is not None:
            return table, None
    values = [arrays.materialize(v) for v in values]
    joined = tack.concat(values)
    return joined, arrays._revision((joined, given or values))


def _entity_starts(topology, kind):
    """Each box's first cell (``kind`` "cells") or point, then the total (i64, host),
    in the box set's order; made once a topology."""
    kept = topology.__dict__.setdefault("_entity_starts", {})
    if kind not in kept:
        cells = topology.box_cells
        live = np.arange(3) < topology.dimension
        counts = (np.prod(cells, axis=1) if kind == "cells"
                  else np.prod(np.where(live, cells + 1, 1), axis=1))
        kept[kind] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return kept[kind]


def _unwritten(stamp, joined, sources):
    """A view sees source writes. A copy is valid while it and its sources are
    unchanged and their storage is private to Tack."""
    if stamp is None:
        return True
    values = (joined, sources)
    return not arrays._outside(values) and stamp == arrays._revision(values)


def box_set(amr, fields=None, level=None, level_field=False, refined=False,
            _collective=False):
    """``amr``'s boxes on this rank as one ``DataSet`` over a ``BoxSetTopology``: the
    cell and point fields ``fields`` (all by default), each box's values end to end,
    and the boxes' marks, refined and hidden cells masked as in each box. Positions are
    implicit, each box's from its image. A field must be alike in every box: values on
    cells (``Constant``) or points (``H1`` of order 1, or ``Values``), of one element
    type, width and unit.

    ``level`` takes one level's boxes alone (a coarse level's refined cells still
    masked; with ``refined``, unmasked too, the cells and points a finer level
    covers taken as the level's own, to compare the coarse level with the finer
    data: ``REFINEDCELL`` and ``REFINEDPOINT`` cleared in a copy of the marks).
    ``level_field`` adds a cell field ``level``, each cell's level (i32), which
    filters carry to what they make: read from each cell's box, nothing stored a
    cell. Collective over the hierarchy's ranks the first time for each ``level``,
    when the set's topology is made and kept on the hierarchy; after that, this rank's
    alone. On the first call, and on a filter's (collective anyway, it passes
    ``_collective``), the ranks agree on the call (``partitioned.agree``): a field
    asked for that some rank's boxes lack, or a ``level`` clash, is raised on every
    rank. The selected fields must have the same layouts across ranks. Empty ranks
    reconstruct them from the populated ranks' results."""
    from tack.dataset.partitioned import agree

    if refined and level is None:
        raise ValueError("refined takes one level's boxes (level=): over every level, "
                         "the finer levels' cells would count each region again")
    from tack.dataset._box_store import store_of

    store = store_of(amr)
    if store is not None and level is None and not refined and not level_field:
        return _of_store(amr, store, field_keys(fields))
    first = level not in amr.__dict__.get("_box_set_parts", {})
    parts = _parts(amr, level)
    boxes = [box for lv, box in amr if level is None or lv == level]
    if amr.world.size == 1 or not (_collective or first):
        return _local_box_set(amr, boxes, parts, field_keys(fields), level, level_field, refined)

    # Resolve and join the fields once, inside the agreement. A rank must report any
    # lookup or layout error before its peers go on to a filter's halo exchange.
    local = None

    def build():
        nonlocal local, fields
        fields = field_keys(fields)
        if boxes:
            local = _local_box_set(amr, boxes, parts, fields, level, level_field, refined)
            return _schema(local)
        return None

    schemas = [s for s in agree(amr.world, build) if s is not None]
    if schemas:
        expected = set(schemas[0])
        for other in schemas[1:]:
            difference = expected.symmetric_difference(other)
            if difference:
                names = sorted({entry[0] for entry in difference})
                raise ValueError(f"box-set fields differ between MPI ranks: {names}; name "
                                 f"the fields to carry (fields=[...]), or give every "
                                 f"rank's boxes the same fields")
        if local is not None:
            return local
        # Already selected, including any generated level. Empty ranks reproduce the
        # actual output fields, independent of the order they were added on each rank.
        parts = (*parts[:5], schemas[0])
        fields = None
    return _local_box_set(amr, boxes, parts, fields, level, level_field, refined)


def _of_store(amr, store, fields):
    """PROTOTYPE: the box set of a table: its arrays as they are."""
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.ghosts import Ghosts
    from tack.dataset.spaces import H1, Constant

    with store.device:
        kept = amr.__dict__.get("_store_parts")
        if kept is None:
            topology = BoxSetTopology(store.span, store.d, store.device)
            starts, rows = store.starts["points"], store.rows()
            shift = _bucket_shift(starts)
            topology.box_levels = store.level_of
            topology.box_lo = store.every[:, 0].copy()
            np_type = store.dtype.numpy_dtype
            positions = _BoxSetPoints(
                tack.array(starts, tack.i64),
                tack.array(rows[:, 0:3].reshape(-1).astype(np_type), store.dtype),
                tack.array(rows[:, 3:6].reshape(-1).astype(np_type), store.dtype),
                tack.array(rows[:, 6:9].reshape(-1).astype(np.int64), tack.i64),
                tack.array(_buckets(starts, shift), tack.i64), shift, store.dtype)
            positions._box_cells = topology.box_cells
            positions._positive_spacing = arrays._revision(positions.spacing)
            kept = amr._store_parts = (topology, positions)
        data = DataSet(*kept, dtype=store.dtype)
        for name, on, whole, unit in store.fields:
            if fields is None or name in fields:
                data.fields[name] = Field(Constant(data) if on == "cells" else H1(data),
                                          whole, unit)
        data.ghosts = Ghosts(cells=store.marks["cells"], points=store.marks["points"])
    return data


def _local_box_set(amr, boxes, layout, fields, level, level_field, refined):
    """Build this rank's dataset using only local operations."""
    from tack.dataset.dataset import DataSet, Field, _fits, _split_key
    from tack.dataset.ghosts import Ghosts
    from tack.dataset.spaces import H1, Constant, Values

    topology, positions, frame, dtype, device, schema = layout
    if level_field and any("level" in box.fields for box in boxes):
        raise ValueError("level_field adds a cell field 'level', which the boxes have "
                         "already: rename theirs, or leave level_field off")
    with device:
        data = DataSet(topology, positions, dtype=dtype, **frame)
        if level_field and fields is not None:
            # A request for the generated field can name its space as well.
            from_boxes = []
            for key in fields:
                name, selector = _split_key(key)
                if name != "level" or not _fits(Constant(data), selector):
                    from_boxes.append(key)
            fields = from_boxes
        if not boxes:
            if fields is not None:
                schema = [_schema_entry(data, schema, key) for key in fields]
            if level_field:
                schema = [e for e in schema if e[0] != "level"]
            _add_empty_fields(data, schema)
            data.ghosts = Ghosts(cells=tack.empty((0,), tack.u8),
                                 points=tack.empty((0,), tack.u8))
            if level_field:
                data.fields["level"] = Field(Constant(data), tack.empty((0,), tack.i32))
            return data
        first = boxes[0]
        names = list(first.fields) if fields is None else list(fields)
        joined = amr.__dict__.setdefault("_box_set_joined", {})
        for name in names:
            if not all(name in box.fields for box in boxes):
                raise KeyError(f"field {name!r} is not in every box")
            parts = [box.fields[name] for box in boxes]     # a name two share: refused
            # A field joined before, while every box holds the same field and values,
            # and, where the join is a copy, none of them was written since (their
            # revisions; a view of the boxes' buffer sees their writes): checking
            # that is a few ms, joining again a few tens (AMR-Wind's boxes).
            kept = joined.get((level, name))
            if (kept is not None and len(kept[0]) == len(parts)
                    and all(a is b for a, b in zip(kept[0], parts))
                    and all(f.values is v for f, v in zip(parts, kept[1]))
                    and _unwritten(kept[4], kept[3], kept[1])):
                kind, values = kept[2], kept[3]
                space = parts[0].space
                if isinstance(space, Values):
                    target = Values(data, space.on)
                else:
                    target = Constant(data) if kind == "cells" else H1(data)
                data.fields[_stored_key(name, target)] = Field(target, values, parts[0].unit)
                continue
            kind = _kind(parts[0])
            if kind is None:
                if fields is None:
                    continue                    # a field a box set does not carry
                raise NotImplementedError(
                    f"a box set carries fields with values on cells or points; {name!r} "
                    f"is in {type(parts[0].space).__name__}")
            values = [f.values for f in parts]       # a table may read them as they are
            space = parts[0].space
            if any(_kind(f) != kind or isinstance(f.space, Values) != isinstance(space, Values)
                   or f.unit != parts[0].unit
                   or arrays.dtype_of(v) != arrays.dtype_of(values[0])
                   or arrays.width_of(v) != arrays.width_of(values[0])
                   for f, v in zip(parts, values)):
                raise ValueError(f"field {name!r} differs between boxes (its values' "
                                 "space, element type, width or unit)")
            if isinstance(space, Values):
                target = Values(data, space.on)
            else:
                target = Constant(data) if kind == "cells" else H1(data)
            together, stamp = _joined_and_stamp(values, [f.values for f in parts],
                                                _entity_starts(topology, kind))
            data.fields[_stored_key(name, target)] = Field(target, together, parts[0].unit)
            if isinstance(together, _BoxTable) and arrays._outside(values):
                # A table over memory Tack did not allocate (a simulation's) holds
                # addresses the simulation may free or move after the step: made
                # again each call, never kept (D1).
                continue
            joined[(level, name)] = (tuple(parts), tuple(f.values for f in parts), kind,
                                     together, stamp)
        marks = [box.ghosts for box in boxes]
        kept = joined.get((level, None))
        if (kept is not None and len(kept[0]) == len(marks)
                and all(a.cells is b and a.points is c
                        for a, b, c in zip(marks, kept[0], kept[1]))
                and _unwritten(kept[4], kept[2], kept[0])
                and _unwritten(kept[5], kept[3], kept[1])):
            data.ghosts = Ghosts(cells=kept[2], points=kept[3])
        else:
            cells, cells_stamp = _joined_and_stamp([m.cells for m in marks])
            points, points_stamp = _joined_and_stamp([m.points for m in marks])
            data.ghosts = Ghosts(cells=cells, points=points)
            joined[(level, None)] = (tuple(m.cells for m in marks),
                                     tuple(m.points for m in marks), cells, points,
                                     cells_stamp, points_stamp)
        if refined:
            data.ghosts = Ghosts(cells=_cleared(data.ghosts.cells, Ghosts.REFINEDCELL),
                                 points=_cleared(data.ghosts.points, Ghosts.REFINEDPOINT))
        if level_field:
            starts = np.concatenate([[0], np.cumsum(np.prod(topology.box_cells, axis=1))])
            shift = _bucket_shift(starts)
            data.fields["level"] = Field(Constant(data), _BoxValues(
                tack.array(starts.astype(np.int64), tack.i64),
                tack.array(topology.box_levels.astype(np.int32), tack.i32),
                tack.array(_buckets(starts, shift), tack.i64), shift, tack.i32))
    return data


def over_box_set(data, fields=None, level=None, level_field=False):
    """``data``'s box set if it is an ``AMRDataSet`` (``box_set``), else ``data``, which
    takes neither ``level`` nor ``level_field`` (they are a hierarchy's)."""
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        return box_set(data, fields, level, level_field, _collective=True)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    return data


# -- groups stacked into structured grids: flying edges over a box set (D6) --------------


@tack.device_class
class _StackedPoints(_Implicit):
    """The points of a group of same-shaped boxes stacked along their last axis (z in
    3D, y in 2D) into one grid: point ``(i, j, kb)`` is point ``(i, j, kb % n)`` of box
    ``boxes[kb // n]`` (``n`` its points along that axis), at its image's ``origin +
    (i, j, k) * spacing``, as the box's ``UniformCoordinates`` gives it."""

    def __init__(self, boxes, origin, spacing, nx, ny, nz, axis, dtype):
        self.boxes = boxes
        self.origin = origin
        self.spacing = spacing
        self.nx, self.ny, self.nz = nx, ny, nz
        self.axis = axis
        count = boxes.shape[0]
        self.point_dims = (nx, ny, nz * count) if axis == 2 else (nx, ny * count)
        _metadata(self, nx * ny * nz * count, 3, dtype)

    @tack.func
    def get_ijk(self, at):
        i = at[0]
        j = at[1]
        k = at[2]
        b = self.boxes[0]
        if self.axis == 2:
            b = self.boxes[k // self.nz]
            k = k % self.nz
        else:
            b = self.boxes[j // self.ny]
            j = j % self.ny
        return [self.origin[3 * b] + i * self.spacing[3 * b],
                self.origin[3 * b + 1] + j * self.spacing[3 * b + 1],
                self.origin[3 * b + 2] + k * self.spacing[3 * b + 2]]

    @tack.func
    def get(self, p):
        i = p % self.nx
        rest = p // self.nx
        if self.axis == 2:
            return self.get_ijk([i, rest % self.ny, rest // self.ny])
        return self.get_ijk([i, rest, 0])


@tack.kernel
def _stacked_points(values, boxes, point_start, per_box, out):
    # A point field in the stacked order: the group's boxes' points one box after
    # another (each box's points are its own, x fastest).
    for t in range(out.shape[0]):
        out[t] = values[point_start[boxes[t // per_box]] + t % per_box]


@tack.kernel
def _stacked_cells(values, boxes, cell_start, layer, depth, out):
    # A cell field in the stacked order: each box's ``depth`` layers of ``layer`` cells,
    # then a layer between it and the next box, hidden, which repeats the box's first
    # layer (any value of the field's element: nothing reads it).
    for t in range(out.shape[0]):
        row = t // layer
        q = row // (depth + 1)
        k = row % (depth + 1)
        if k == depth:
            k = 0
        out[t] = values[cell_start[boxes[q]] + k * layer + t % layer]


@tack.kernel
def _stacked_marks(marks, boxes, cell_start, layer, depth, hidden, out):
    # The cell marks in the stacked order, the layers between boxes ``hidden``.
    for t in range(out.shape[0]):
        row = t // layer
        q = row // (depth + 1)
        k = row % (depth + 1)
        if k == depth:
            out[t] = tack.u8(hidden)
        else:
            out[t] = marks[cell_start[boxes[q]] + k * layer + t % layer]


def _box_bounds(topology, positions):
    """Each box's least and greatest corner, ``(n, 3)`` host arrays each, from its
    image's origin, spacing and points; kept on the topology."""
    if "_bounds" not in topology.__dict__:
        origin = positions.origin.numpy().reshape(-1, 3).astype(np.float64)
        spacing = positions.spacing.numpy().reshape(-1, 3).astype(np.float64)
        dims = positions.dims.numpy().reshape(-1, 3).astype(np.float64)
        far = origin + (dims - 1) * spacing
        topology._bounds = (np.minimum(origin, far), np.maximum(origin, far))
    return topology._bounds


def plane_boxes(data, plane, values):
    """Which boxes of the box set ``data`` a plane (``implicit.Plane``) at signed
    distances ``values`` can cut: a box whose corners lie on one side of every value
    makes nothing. A host mask over the boxes."""
    lo, hi = _box_bounds(data.topology, data.geometry.values)
    if any(data.origin):
        plane = plane._relative_to(data.origin)
    normal = np.array([plane.nx, plane.ny, plane.nz], np.float64)
    origin = np.array([plane.ox, plane.oy, plane.oz], np.float64)
    corners = np.stack([np.where(np.array([(c >> a) & 1 for a in range(3)], bool), hi, lo)
                        for c in range(8)])                     # (8, boxes, 3)
    distance = (corners - origin) @ normal                      # (8, boxes)
    low, high = distance.min(axis=0), distance.max(axis=0)
    slack = 1e-9 * max(float(np.abs(hi - lo).max()) if len(lo) else 1.0, 1.0)
    keep = np.zeros(len(low), bool)
    for v in np.atleast_1d(np.asarray(values, np.float64)):
        keep |= (low - slack <= v) & (v <= high + slack)
    return keep


@tack.device_class
class _StackedPointValues(_Implicit):
    """A point field of the box set in a group's stacked order (``_stacked_points``'
    order), read where it is: entry ``t`` is point ``t % per_box`` of the group's box
    ``t // per_box``."""

    def __init__(self, values, boxes, point_start, per_box, length):
        self.values, self.boxes, self.point_start = values, boxes, point_start
        self.per_box = per_box
        _metadata(self, length, arrays.width_of(values), arrays.dtype_of(values))

    @tack.func
    def get(self, t):
        return self.values[self.point_start[self.boxes[t // self.per_box]]
                           + t % self.per_box]


@tack.device_class
class _StackedCellValues(_Implicit):
    """A cell field of the box set in a group's stacked order (``_stacked_cells``'),
    read where it is; a hidden layer between boxes reads the box's first layer."""

    def __init__(self, values, boxes, cell_start, layer, depth, length):
        self.values, self.boxes, self.cell_start = values, boxes, cell_start
        self.layer, self.depth = layer, depth
        _metadata(self, length, arrays.width_of(values), arrays.dtype_of(values))

    @tack.func
    def get(self, t):
        row = t // self.layer
        q = row // (self.depth + 1)
        k = row % (self.depth + 1)
        if k == self.depth:
            k = 0
        return self.values[self.cell_start[self.boxes[q]] + k * self.layer
                           + t % self.layer]


def stacked(data, fields=None, keep=None, copied=()):
    """The box set ``data``'s groups, each a structured grid of its boxes stacked along
    their last axis, the layers of cells between boxes hidden (``Ghosts.HIDDENCELL``),
    so filters' structured paths (flying edges) run on each: ``[DataSet]``, a group
    each, with the point and cell fields ``fields`` (all by default) in the stacked
    order and the cell marks gathered so. The fields are views of the box set's
    arrays (``_StackedPointValues``, ``_StackedCellValues``: an index computed a read, nothing
    copied), but those in ``copied``, gathered into an array each, for a field a
    filter reads many times (the one flying edges cuts). A filter that leaves hidden
    cells out gives each box's own result. ``keep``, a host mask over the boxes,
    leaves the others out (a group with none, whole)."""
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.ghosts import Ghosts
    from tack.dataset.spaces import H1, Constant, Values
    from tack.dataset.topology import StructuredTopology

    topology = data.topology
    positions = data.geometry.values
    d = topology.dimension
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
            nx, ny = cx + 1, cy + 1
            if d == 3:
                nz = cz + 1
                grid = StructuredTopology((nx, ny, nz * nb), id_dtype=topology.id_dtype)
                layer, depth = cx * cy, cz
            else:
                nz = 1
                grid = StructuredTopology((nx, ny * nb), id_dtype=topology.id_dtype)
                layer, depth = cx, cy
            points = _StackedPoints(boxes, positions.origin, positions.spacing, nx, ny, nz,
                                    d - 1, data.dtype)
            piece = DataSet(grid, Field(H1(grid), points, data.unit), dtype=data.dtype,
                            **data._frame())
            for name in names:
                field = data.fields[name]
                # A view reads the field where it is, an implicit array too (computed
                # a read); a copy reads it once.
                values = (arrays.materialize(field.values) if name in copied
                          else field.values)
                on = "cells" if (isinstance(field.space, Constant) or (
                    isinstance(field.space, Values) and field.space.on == "cells")) else "points"
                element = (tack.vec(arrays.width_of(values), arrays.dtype_of(values))
                           if arrays.width_of(values) else arrays.dtype_of(values))
                if on == "cells":
                    if name in copied:
                        gathered = tack.empty((grid.num_cells,), element)
                        _stacked_cells(values, boxes, topology.cell_start, layer, depth,
                                       gathered)
                    else:
                        gathered = _StackedCellValues(values, boxes, topology.cell_start,
                                                      layer, depth, grid.num_cells)
                    target = (Values(piece, "cells") if isinstance(field.space, Values)
                              else Constant(piece))
                else:
                    if name in copied:
                        gathered = tack.empty((grid.num_points,), element)
                        _stacked_points(values, boxes, topology.point_start,
                                        nx * ny * nz, gathered)
                    else:
                        gathered = _StackedPointValues(values, boxes, topology.point_start,
                                                       nx * ny * nz, grid.num_points)
                    target = (Values(piece, "points") if isinstance(field.space, Values)
                              else H1(piece))
                piece.fields[name] = Field(target, gathered, field.unit)
            cell_marks = tack.empty((grid.num_cells,), tack.u8)
            if marks is not None:
                _stacked_marks(marks, boxes, topology.cell_start, layer, depth,
                               int(Ghosts.HIDDENCELL), cell_marks)
            else:
                _hidden_layers(layer, depth, int(Ghosts.HIDDENCELL), cell_marks)
            piece.ghosts = Ghosts(cells=cell_marks)
            out.append(piece)
    return out


@tack.kernel
def _hidden_layers(layer, depth, hidden, out):
    for t in range(out.shape[0]):
        out[t] = tack.u8(hidden) if (t // layer) % (depth + 1) == depth else tack.u8(0)


@tack.kernel
def _shifted(rows, base, out, at):
    for t in range(rows.shape[0]):
        out[at + t] = rows[t] + base


@tack.kernel
def _placed(values, out, at):
    for t in range(values.shape[0]):
        out[at + t] = values[t]


def appended(pieces):
    """Unstructured datasets of one cell shape end to end as one: their points, cells
    and the fields every piece has, numbered piece after piece; no point merged. The
    pieces' positions are taken relative to the first's origin (each rebased to it),
    and their marks are joined where any piece has them (none where a piece has
    none: owned)."""
    given = list(pieces)
    out = Appending(sum(p.num_points for p in given if p.num_cells),
                    sum(p.num_cells for p in given))
    for piece in given:
        out.add(piece)
    return out.finish()


class Appending:
    """``appended``'s dataset, written a piece at a time into arrays sized once by the
    pieces' totals, ``num_points`` (of the pieces with cells) and ``num_cells``, known
    beforehand. A caller that makes its pieces one at a time (``subdivide`` of a
    hierarchy, box after box) then holds the output and one piece, not every piece
    and then their join (twice the output). ``add`` each piece in order, then
    ``finish``."""

    def __init__(self, num_points, num_cells):
        self.num_points = int(num_points)
        self.num_cells = int(num_cells)
        self.given = None           # the first piece: the result if none has cells
        self.device = None          # the first piece with cells sets the layout
        self.marks = {}
        self.at = self.base = self.cell_at = 0

    def add(self, piece):
        """Writes ``piece`` after the pieces before it."""
        if self.given is None and self.num_cells == 0:
            self.given = piece
        if not piece.num_cells:
            return
        groups = piece.topology.groups()
        if self.device is None:
            self._start(piece)
        else:
            piece = piece.rebased(self.frame["origin"])
        if len(groups) != 1 or int(groups[0].shape.ID) != self.shape:
            # Its connectivity is sized cells times one shape's points: cells of other
            # shapes (a clip's) would be written past its end.
            raise ValueError("appended joins datasets of one cell shape")
        if (self.base + piece.num_points > self.num_points
                or self.cell_at + piece.num_cells > self.num_cells):
            raise ValueError("appended's pieces hold more than the totals given")
        with self.device:
            connectivity = arrays.materialize(piece.topology.connectivity)
            _shifted(connectivity, self.base, self.rows, self.at)
            _placed(arrays.materialize(piece.geometry.values), self.positions, self.base)
            for name in list(self.fields):
                if name not in piece.fields:
                    del self.fields[name]           # not every piece has it
                    continue
                _placed(arrays.materialize(piece.fields[name].values), self.fields[name][0],
                        self.cell_at if self.fields[name][1] else self.base)
            for kind, at, count in (("cells", self.cell_at, self.num_cells),
                                    ("points", self.base, self.num_points)):
                part = None if piece.ghosts is None else getattr(piece.ghosts, kind)
                if part is not None:
                    if kind not in self.marks:      # none before: owned
                        self.marks[kind] = tack.zeros((count,), tack.u8)
                    _placed(arrays.materialize(part), self.marks[kind], at)
        self.at += int(connectivity.shape[0])
        self.base += piece.num_points
        self.cell_at += piece.num_cells

    def _start(self, first):
        from tack.dataset.spaces import Constant, Values

        self.device = first.device
        self.dtype = first.dtype
        self.frame = first._frame()
        group = first.topology.groups()[0]
        self.shape = int(group.shape.ID)
        per_cell = int(group.shape.NUM_POINTS)
        # As the topology sizes its ids (12 a cell), so the rows are not copied into it.
        self.idt = ids.choose(None, max(self.num_points, per_cell * self.num_cells,
                                        12 * self.num_cells))
        with first.device:
            self.rows = tack.empty((self.num_cells * per_cell,), self.idt)
            self.positions = tack.empty((self.num_points,),
                                        arrays.element_type(first.geometry.values))
            self.fields = {}
            for name, field in first.fields.items():
                on_cells = isinstance(field.space, Constant) or (
                    isinstance(field.space, Values) and field.space.on == "cells")
                self.fields[name] = (tack.empty(
                    (self.num_cells if on_cells else self.num_points,),
                    arrays.element_type(field.values)), on_cells,
                    "constant" if isinstance(field.space, Constant) else
                    field.space.on if isinstance(field.space, Values) else None, field.unit)

    def finish(self):
        """The joined dataset (the first piece given if none has cells; None if no
        piece was given)."""
        from tack.dataset.dataset import DataSet, Field
        from tack.dataset.ghosts import Ghosts
        from tack.dataset.spaces import H1, Constant, Values
        from tack.dataset.topology import UnstructuredTopology, uniform_cells

        if self.device is None:
            return self.given
        if (self.base, self.cell_at) != (self.num_points, self.num_cells):
            raise ValueError("appended's pieces hold less than the totals given")
        with self.device:
            types, offsets = uniform_cells(self.shape, self.num_cells, self.idt)
            topology = UnstructuredTopology(types, offsets, self.rows,
                                            num_points=self.num_points)
            out = DataSet(topology, self.positions, dtype=self.dtype, **self.frame)
            for name, (values, _, on, unit) in self.fields.items():
                # Values on its entities, a constant a cell, or H1 (no piece's space
                # held, which would hold the piece).
                space = H1(out) if on is None else Constant(out) if on == "constant" \
                    else Values(out, on)
                out.fields[name] = Field(space, values, unit)
            if self.marks:
                out.ghosts = Ghosts(cells=self.marks.get("cells"),
                                    points=self.marks.get("points"))
        return out


def by_groups(algorithm, data, *args, fields=None, keep=None, stack=None, copied=(),
              **kwargs):
    """``algorithm`` (``contour``, ``slice``) of the box set ``data`` run on each of its
    groups stacked into one structured grid (``stacked``), so it takes its structured
    path; the groups' results appended (``appended``). ``fields`` are the algorithm's
    (what it carries); ``stack``, the fields stacked (all by default: what it reads and
    carries), views of the box set's arrays but those in ``copied`` (the field it
    cuts). ``keep``, a host mask over the boxes, leaves out those that can make
    nothing."""
    if data.topology.num_cells == 0:
        return _nothing_cut(data, fields)           # a rank without boxes
    if keep is not None and not keep.any():
        keep = keep.copy()
        keep[0] = True              # one box, which makes nothing: an empty result
    return appended([algorithm(piece, *args, fields=fields, **kwargs)
                     for piece in stacked(data, stack, keep, copied)])


def _nothing_cut(data, fields):
    """What a cut of an empty box set makes: no triangles (lines in 2D), with the
    fields a cut carries (``fields``, all by default), empty, in their spaces."""
    from tack.dataset import shapes
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1, Constant, Values
    from tack.dataset.topology import UnstructuredTopology, uniform_cells

    shape = shapes.Triangle if data.topology.dimension == 3 else shapes.Line
    idt = data.topology.id_dtype
    with data.device:
        types, offsets = uniform_cells(int(shape.ID), 0, idt)
        topology = UnstructuredTopology(types, offsets, tack.empty((0,), idt), num_points=0)
        out = DataSet(topology, tack.empty((0,), tack.vec(3, data.dtype)), dtype=data.dtype,
                      **data._frame())
        names = list(data.fields) if fields is None else [n for n in fields
                                                          if isinstance(n, str)]
        for name in names:
            field = data.fields[name]
            values = field.values
            element = (tack.vec(arrays.width_of(values), arrays.dtype_of(values))
                       if arrays.width_of(values) else arrays.dtype_of(values))
            if isinstance(field.space, Values):
                space = Values(out, field.space.on)
            else:
                space = Constant(out) if isinstance(field.space, Constant) else H1(out)
            out.fields[name] = Field(space, tack.empty((0,), element), field.unit)
    return out


def needed(data, field, fields):
    """The fields of a hierarchy's box set a cut of ``field`` (a name, or not) reads
    and carries (``fields``: all by default, one key or several, normalized once by
    the caller where it may be an iterator), plus ``level`` when asked for: what
    ``box_set`` joins and ``by_groups`` stacks, as keys (a name, or ``(name,
    space)``). ``None`` for all."""
    keys = field_keys(fields)
    if keys is None:
        return None
    names = []
    for key in keys:
        if key not in names:
            names.append(key)               # (name, space) kept whole: two may share a name
    if isinstance(field, str) and field not in names:
        names.append(field)
    return names


def _stored_key(key, target):
    """The key a box set stores a field asked for by ``key`` under: the name, and with
    a space given, the kind of the space it is in (``target``)."""
    return key if isinstance(key, str) else (key[0], type(target))


def _schema_space(data, entry):
    """The field space described by a box-set schema entry on ``data``."""
    from tack.dataset.spaces import H1, Constant, Values

    if entry[5] is not None:
        return Values(data, entry[5])
    return Constant(data) if entry[1] == "cells" else H1(data)


def _schema_entry(data, schema, key):
    """Resolve a cached empty rank's selector with the same rules as DataSet.fields."""
    from tack.dataset.dataset import _fits, _split_key

    name, selector = _split_key(key)
    matches = [e for e in schema if e[0] == name and _fits(_schema_space(data, e), selector)]
    if not matches:
        raise KeyError(f"field {key!r} is not in the hierarchy's boxes")
    if len(matches) > 1:
        raise KeyError(f"{key!r} names {len(matches)} fields: give the field's space")
    return matches[0]


def _add_empty_fields(data, schema):
    """Rebuild selected fields, including same-named fields in different spaces."""
    from tack.dataset.dataset import Field

    for entry in schema:
        name, _, element, width, unit, _ = entry
        space = _schema_space(data, entry)
        values = tack.empty((0,), tack.vec(width, element) if width else element)
        data.fields[name, space] = Field(space, values, unit)


def field_keys(fields):
    """A filter's ``fields`` as it may be given -- ``None`` (all), one field's key (a
    name, or ``(name, space)``), or several -- as ``None`` or a list of keys: a name is
    not a sequence of letters."""
    from tack.dataset.dataset import is_field_key

    if fields is None:
        return None
    return [fields] if is_field_key(fields) else list(fields)


def layout_of(out):
    """What a rank tells the others of its part ``out`` of what a filter makes of a
    hierarchy (None for none), so a rank without boxes can make an empty one alike
    (``like_others``) without a collective the others do not enter: its cell shape,
    element type, frame, fields and marks. Small and picklable, for a gather
    (``partitioned.agree``)."""
    if out is None:
        return None
    groups = out.topology.groups() if out.num_cells else []
    marks = None if out.ghosts is None else (out.ghosts.cells is not None,
                                             out.ghosts.points is not None)
    return (int(groups[0].shape.ID) if groups else None, out.dtype, out._frame(),
            _schema(out), marks)


def like_others(out, layouts):
    """``out``, or where it is None (a rank without boxes) an empty dataset as the first
    of every rank's ``layouts`` (``layout_of``) with a cell shape is; None if every
    rank's is None."""
    every = [m for m in layouts if m is not None]
    if out is not None or not every:
        return out
    return _empty_as(next((m for m in every if m[0] is not None), every[0]))


def _empty_as(layout):
    """An empty unstructured dataset of ``layout`` (``layout_of``'s): no points, no cells
    of its shape, its fields and marks with no values, on the default device."""
    from tack.dataset import shapes
    from tack.dataset.dataset import DataSet
    from tack.dataset.ghosts import Ghosts
    from tack.dataset.topology import UnstructuredTopology, uniform_cells
    from tack.runtime.dispatch import as_device, get_backend

    shape, dtype, frame, schema, marks = layout
    with as_device(get_backend()):
        types, offsets = uniform_cells(shape if shape is not None else int(shapes.Vertex.ID),
                                       0, tack.i32)
        topology = UnstructuredTopology(types, offsets, tack.empty((0,), tack.i32),
                                        num_points=0)
        out = DataSet(topology, tack.empty((0,), tack.vec(3, dtype)), dtype=dtype, **frame)
        _add_empty_fields(out, schema)
        if marks is not None:
            out.ghosts = Ghosts(cells=tack.empty((0,), tack.u8) if marks[0] else None,
                                points=tack.empty((0,), tack.u8) if marks[1] else None)
    return out
