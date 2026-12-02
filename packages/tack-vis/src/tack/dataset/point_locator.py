# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Finding points near points: uniform bins over a dataset's points.

``PointLocator`` puts each point in a bin of a uniform grid over the points'
box and sorts the points by bin (``buckets.bucket_order``: a count, a scan, a
scatter, each bin in index order), as VTK's ``vtkStaticPointLocator`` does.
Nothing is atomic, so every query visits the same points in the same order
every time. Distances are compared through ``squared_length``, whose products
no backend fuses into its sum, so which points are within a radius, and which
are the k nearest, is the same on every backend; the squared distances
``nearest`` reports agree to rounding.

A kernel searches through ``locator.grid()``, a ``@tack.device_class`` holding
the sorted points and the grid: ``span(x, r)`` gives the bins a ball touches,
``first(b)``/``end(b)`` the slots of bin ``b`` and ``point(s)`` the point in
slot ``s``. The host queries -- ``neighbors`` (every point within a radius,
CSR) and ``nearest`` (the k nearest) -- are such kernels.

Positions are the geometry's values, relative to the dataset's origin; query
points given as a host array are world positions, taken relative to it in
double precision, as ``probe`` takes them.

A periodic box (``periodic=``, a cosmology simulation's) makes the bins tile the
box exactly and wrap: distances are to the nearest image of each point, and a
search reaches across the faces. A search radius must stay under half the box.
An axis may be left open (``None`` for its side or corners: a flow periodic in
its span alone): along it the bins cover the points, as without a box. A box
many times the points' extent along an axis is refused (``_BOX_OVER_POINTS``):
its bins would hold all the points in a few, and the points never meet across
its faces there anyway.
"""

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.dataset.buckets import bucket_order
from tack.runtime.dispatch import on_inputs_device

__all__ = ["PointLocator"]

#: The most neighbours ``nearest`` keeps in private arrays; more are kept in the
#: output's rows.
_PRIVATE_K = 32
#: Bins along one axis at most, and bins in all at most per point.
_AXIS_BINS = 1 << 20
_BINS_PER_POINT = 4
#: A periodic box's side at most this many times the points' extent along it.
_BOX_OVER_POINTS = 8


@tack.func
def squared_length(d):
    """``d.dot(d)``, each product a value of its own: a GPU may fuse a product into
    a sum within one expression, rounding once where the CPU rounds twice, and a
    comparison of such distances could then fall the other way. Named products
    are rounded alike everywhere."""
    xx = d[0] * d[0]
    yy = d[1] * d[1]
    zz = d[2] * d[2]
    return xx + yy + zz


@tack.device_class
class _PointGrid:
    """The sorted points and their grid, for kernels: a bin is
    ``i + nx * (j + ny * k)``, its points ``point(s)`` for ``s`` in
    ``range(first(b), end(b))``, in index order; ``offset(p, x)`` is point
    ``p`` less ``x``. Along a periodic axis (``PX``, ``PY``, ``PZ``, compiled in)
    bin indices wrap and ``offset`` is to the nearest image."""

    PX = 0
    PY = 0
    PZ = 0

    def __init__(self, positions, order, starts, origin, inverse, dims, side, box=None):
        self.positions = positions
        self.order = order
        self.starts = starts
        self.ox, self.oy, self.oz = (float(v) for v in origin)
        self.ix, self.iy, self.iz = (float(v) for v in inverse)
        self.nx, self.ny, self.nz = (int(v) for v in dims)
        #: The smallest bin side along an axis the points span: a ball of this
        #: radius times L about a point lies within L rings of its bin.
        self.side = float(side)
        self.rings = int(max(dims))
        self.lx = self.ly = self.lz = 0.0
        if box is not None:
            # A side of 0: an open axis.
            self.lx, self.ly, self.lz = (float(v) for v in box)
            self.PX, self.PY, self.PZ = (int(v > 0) for v in box)
            # Each wrapped bin once: offsets -(n - 1) // 2 to n // 2.
            self.rings = int(max((int(n) + 1) // 2 if v > 0 else int(n)
                                 for n, v in zip(dims, box)))

    @tack.func
    def _axis(self, x, o, inverse, n, periodic):
        i = tack.i64(floor((x - o) * inverse))
        if periodic == 0:
            i = min(max(i, 0), n - 1)
        return i

    @tack.func
    def _wrap(self, i, n, periodic):
        w = i
        if periodic == 1:
            w = i % n
        return w

    @tack.func
    def cell(self, x):
        """The bin's indices along each axis for position ``x``: clamped to the grid,
        or wrapped into the box."""
        return (self._wrap(self._axis(x[0], self.ox, self.ix, self.nx, self.PX), self.nx,
                           self.PX),
                self._wrap(self._axis(x[1], self.oy, self.iy, self.ny, self.PY), self.ny,
                           self.PY),
                self._wrap(self._axis(x[2], self.oz, self.iz, self.nz, self.PZ), self.nz,
                           self.PZ))

    @tack.func
    def _range(self, x, r, o, inverse, n, periodic):
        lo = self._axis(x - r, o, inverse, n, periodic)
        hi = self._axis(x + r, o, inverse, n, periodic)
        if periodic == 1:
            hi = min(hi, lo + n - 1)          # one box width: no bin twice
        return lo, hi

    @tack.func
    def span(self, x, r):
        """The bins a ball of radius ``r`` about ``x`` touches: ``(i0, i1, j0, j1,
        k0, k1)``, inclusive; clamped to the grid, or along a periodic axis unwrapped
        (``bin`` wraps them) and at most one box wide."""
        i0, i1 = self._range(x[0], r, self.ox, self.ix, self.nx, self.PX)
        j0, j1 = self._range(x[1], r, self.oy, self.iy, self.ny, self.PY)
        k0, k1 = self._range(x[2], r, self.oz, self.iz, self.nz, self.PZ)
        return i0, i1, j0, j1, k0, k1

    @tack.func
    def bin(self, i, j, k):
        return (self._wrap(i, self.nx, self.PX)
                + self.nx * (self._wrap(j, self.ny, self.PY)
                             + self.ny * self._wrap(k, self.nz, self.PZ)))

    @tack.func
    def _image(self, d, length, periodic):
        e = d
        if periodic == 1:
            shift = length * floor(d / length + 0.5)      # its own value: not fused
            e = d - shift
        return e

    @tack.func
    def offset(self, p, x):
        """Point ``p`` less ``x``: to its nearest image along the periodic axes."""
        d = self.positions[p] - x
        if self.PX + self.PY + self.PZ > 0:
            d = [self._image(d[0], self.lx, self.PX), self._image(d[1], self.ly, self.PY),
                 self._image(d[2], self.lz, self.PZ)]
        return d

    @tack.func
    def distance2(self, p, x):
        """The squared distance from ``x`` to point ``p`` (its nearest image in a
        periodic box), the same bits on every backend."""
        return squared_length(self.offset(p, x))

    @tack.func
    def ring_bin(self, i, c, n, periodic):
        """Whether bin ``i`` along an axis of ``n`` bins is one to search about bin
        ``c``: within the grid, or along a periodic axis (``periodic`` 1) one of the
        ``n`` wrapped offsets from ``c``."""
        ok = i >= 0 and i < n
        if periodic == 1:
            ok = i - c >= -((n - 1) // 2) and i - c <= n // 2
        return ok

    @tack.func
    def first(self, b):
        return self.starts[b]

    @tack.func
    def end(self, b):
        return self.starts[b + 1]

    @tack.func
    def point(self, s):
        return self.order[s]


@tack.kernel
def _bins(grid, keys):
    for p in range(keys.shape[0]):
        i, j, k = grid.cell(grid.positions[p])
        keys[p] = grid.bin(i, j, k)


@tack.kernel
def _count_within(grid, queries, r, own, counts):
    for q in range(counts.shape[0]):
        x = queries[q]
        r2 = r * r
        i0, i1, j0, j1, k0, k1 = grid.span(x, r)
        c = 0
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    b = grid.bin(i, j, k)
                    for s in range(grid.first(b), grid.end(b)):
                        p = grid.point(s)
                        if grid.distance2(p, x) <= r2 and (own == 0 or p != q):
                            c += 1
        counts[q] = c


@tack.kernel
def _fill_within(grid, queries, r, own, offsets, ids):
    for q in range(queries.shape[0]):
        x = queries[q]
        r2 = r * r
        i0, i1, j0, j1, k0, k1 = grid.span(x, r)
        at = offsets[q]
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    b = grid.bin(i, j, k)
                    for s in range(grid.first(b), grid.end(b)):
                        p = grid.point(s)
                        if grid.distance2(p, x) <= r2 and (own == 0 or p != q):
                            ids[at] = p
                            at += 1


@tack.func
def _nearest_into(grid, x, q, own, k, best_d, best_i, base):
    # Rings of bins about x's bin, outwards, until the k-th distance is within
    # the rings searched; the k best kept sorted by (distance, id) in
    # best_d[base:base + k] and best_i[base:base + k]. The number found.
    found = 0
    ci, cj, ck = grid.cell(x)
    ring = 0
    searching = 1
    while searching == 1:
        for kk in range(ck - ring, ck + ring + 1):
            for jj in range(cj - ring, cj + ring + 1):
                for ii in range(ci - ring, ci + ring + 1):
                    inside = (grid.ring_bin(ii, ci, grid.nx, grid.PX)
                              and grid.ring_bin(jj, cj, grid.ny, grid.PY)
                              and grid.ring_bin(kk, ck, grid.nz, grid.PZ))
                    far = max(abs(ii - ci), max(abs(jj - cj), abs(kk - ck)))
                    if inside and far == ring:
                        b = grid.bin(ii, jj, kk)
                        for s in range(grid.first(b), grid.end(b)):
                            p = grid.point(s)
                            if own == 0 or p != q:
                                d2 = grid.distance2(p, x)
                                last = base + k - 1
                                take = 0
                                if found < k:
                                    take = 1
                                elif d2 < best_d[last] or (d2 == best_d[last]
                                                           and p < best_i[last]):
                                    take = 1
                                if take == 1:
                                    at = base + min(found, k - 1)
                                    moving = 1
                                    while moving == 1 and at > base:
                                        if best_d[at - 1] > d2 or (best_d[at - 1] == d2
                                                                   and best_i[at - 1] > p):
                                            best_d[at] = best_d[at - 1]
                                            best_i[at] = best_i[at - 1]
                                            at -= 1
                                        else:
                                            moving = 0
                                    best_d[at] = d2
                                    best_i[at] = p
                                    found = min(found + 1, k)
        reach = ring * grid.side
        if found == k and best_d[base + k - 1] <= reach * reach:
            searching = 0
        if ring >= grid.rings:
            searching = 0
        ring += 1
    return found


@tack.kernel
def _nearest(grid, queries, k, own, ids, d2s):
    # At most _PRIVATE_K (32) neighbours, kept in private arrays.
    for q in range(queries.shape[0]):
        best_d = tack.local_array_like(d2s, 32)
        best_i = tack.local_array_like(ids, 32)
        found = _nearest_into(grid, queries[q], q, own, k, best_d, best_i, 0)
        for t in range(k):
            if t < found:
                ids[q * k + t] = best_i[t]
                d2s[q * k + t] = best_d[t]
            else:
                ids[q * k + t] = -1
                d2s[q * k + t] = -1.0


@tack.kernel
def _nearest_in_rows(grid, queries, k, own, ids, d2s):
    # More neighbours, kept in the query's row of the output.
    for q in range(queries.shape[0]):
        found = _nearest_into(grid, queries[q], q, own, k, d2s, ids, q * k)
        for t in range(found, k):
            ids[q * k + t] = -1
            d2s[q * k + t] = -1.0


class PointLocator:
    """Uniform bins over ``data``'s points, for finding points near points; build
    once, query many times. ``bin_size`` is a bin's side (in the geometry's
    units); by default bins hold about ``points_per_bin`` points each, cubes
    along the axes the points span.

    ``periodic`` is a periodic box, in world coordinates: its side (a number,
    the box from zero), its three sides, or ``(lower, upper)`` corners. The bins
    then tile the box exactly, points outside it are wrapped in, and every
    distance is to a point's nearest image. ``None`` for a side, or for an
    axis's lower and upper corner, leaves that axis open: ``(None, None, 5.0)``
    is periodic along z alone, every 5. A periodic side more than
    ``_BOX_OVER_POINTS`` (8) times the points' extent along it is refused: leave
    that axis open, since the points never meet across its faces.

    It records the geometry it was made from and that geometry's state
    (``serves``), as ``CellLocator`` does: filters take it for any dataset of
    the same topology and geometry, and refuse it once Tack has written the
    positions since."""

    @on_inputs_device
    def __init__(self, data, bin_size=None, points_per_bin=4, periodic=None):
        from tack.dataset.algorithms._common import _length
        from tack.dataset.carry import _point_values
        from tack.dataset.dataset import DataSet
        from tack.dataset.spaces import H1

        bin_size = _length(data, bin_size, "the bin size")
        periodic = _length(data, periodic, "the periodic box")
        if not isinstance(data.geometry.space, H1):
            raise TypeError("a PointLocator needs an H1 geometry: one position per point")
        if bin_size is not None and not bin_size > 0:
            raise ValueError(f"bin_size must be positive, not {bin_size!r}")
        #: The points, without the fields.
        self.data = DataSet(data.topology, data.geometry, **data._frame())
        self._geometry = data.geometry.values
        self._revision = arrays._revision(self._geometry)
        n = data.num_points
        self.positions = arrays.materialize(_point_values(data.geometry.values, n))
        #: The periodic box, ``(lower, upper)`` in world coordinates (an open
        #: axis's two the same, 0), or None.
        self.periodic = periodic_box(periodic)
        if n:
            x = arrays.to_host(self.positions).reshape(-1, 3).astype(np.float64)
            low, high = x.min(axis=0), x.max(axis=0)
        else:
            low = high = np.zeros(3)
        axes = periodic_axes(self.periodic)
        if axes.any():
            _check_box(self.periodic, axes, high - low, n)
            low = np.where(axes, np.asarray(self.periodic[0]) - np.asarray(data.origin), low)
            high = np.where(axes, np.asarray(self.periodic[1]) - np.asarray(data.origin), high)
        extent = high - low
        size = max(float(extent.max()), 1e-30)
        live = extent > 1e-9 * size
        if bin_size is None:
            volume = float(np.prod(extent[live])) if live.any() else 0.0
            side = (volume * points_per_bin / max(n, 1)) ** (1.0 / max(int(live.sum()), 1))
        else:
            side = float(bin_size)
        side = max(side, 1e-30)
        # Bins that tile a periodic axis exactly (at most the side asked), or
        # cover the points.
        def count(side):
            steps = extent / side
            return np.where(live, np.clip(np.where(axes, np.floor(steps), np.ceil(steps)),
                                          1, _AXIS_BINS), 1)

        dims = count(side)
        while live.any() and np.prod(dims) > max(_BINS_PER_POINT * n, 1):
            side *= 2.0                  # too fine for the points: coarser bins
            dims = count(side)
        self.dims = dims.astype(np.int64)
        self.origin = low
        self.inverse = np.where(live, self.dims / np.where(live, extent, 1.0), 0.0)
        sides = np.where(live, extent / self.dims, np.inf)
        self.side = float(sides.min()) if live.any() else 1e30
        self._box = None if self.periodic is None else np.where(axes, extent, 0.0)
        nbins = int(np.prod(self.dims))
        keys = tack.empty((n,), tack.i64)
        self.order = self.starts = tack.empty((1,), tack.i64)    # for the binning grid
        if n:
            _bins(self.grid(), keys)
        self.order, self.starts = bucket_order(keys, nbins)

    @property
    def _device(self):
        # Its dataset's: searches run there, host query points included.
        data = self.__dict__.get("data")
        return data._device if data is not None else None

    def serves(self, data, periodic=None):
        """Whether it finds ``data``'s points as they are -- the topology and the
        geometry's values it was made from, with nothing written to them by Tack
        since -- in the periodic box given (or none)."""
        return (data.topology is self.data.topology
                and data.geometry.values is self._geometry
                and arrays._revision(self._geometry) == self._revision
                and self.periodic == periodic_box(periodic))

    def grid(self):
        """The sorted points and the grid, as a template for kernels (``_PointGrid``)."""
        return _PointGrid(self.positions, self.order, self.starts, self.origin,
                          self.inverse, self.dims, self.side, self._box)

    def check_radius(self, radius):
        """Refuse a search radius of half a periodic box or more: a point's nearest
        image is then not the only one within it."""
        if self._box is not None:
            across = float(np.min(self._box[self._box > 0]))
            if radius >= 0.5 * across:
                raise ValueError(f"a radius of {radius} reaches half the periodic box "
                                 f"({across} across): search less far")

    def _queries(self, points):
        """``(queries, own)``: the locator's own points, or ``points`` -- a host array
        of world positions, or a Tack array of 3-vectors relative to the origin."""
        if points is None:
            return self.positions, 1
        if isinstance(points, tack.Array):
            return points, 0
        from tack.dataset.dataset import relative_positions

        local = relative_positions(points, self.data.origin, self.data.unit)
        dtype = self.data.dtype
        queries = tack.empty((len(local),), tack.vec(3, dtype))
        if len(local):
            tack.copyto(queries, local.astype(dtype.numpy_dtype))
        return queries, 0

    @on_inputs_device
    def neighbors(self, radius, points=None):
        """Every point within ``radius`` (inclusive) of each query point, CSR:
        ``(offsets, ids)``, the neighbours of query ``q`` at ``ids[offsets[q]:
        offsets[q + 1]]``, by bin and then by index. The queries are the points
        themselves (each leaving itself out) unless ``points`` are given."""
        from tack.dataset.algorithms._common import _length

        radius = _length(self.data, radius, "the radius")
        if not radius >= 0:
            raise ValueError(f"radius must be at least zero, not {radius!r}")
        self.check_radius(radius)
        queries, own = self._queries(points)
        m = int(queries.shape[0])
        id_dtype = self.data.id_dtype
        counts = tack.empty((m,), id_dtype)
        offsets = tack.empty((m + 1,), id_dtype)
        if m == 0:
            offsets.fill(0)
            return offsets, tack.empty((0,), id_dtype)
        grid = self.grid()
        _count_within(grid, queries, float(radius), own, counts)
        total = exclusive_scan(counts, offsets, m, close=True)
        ids = tack.empty((int(total),), id_dtype)
        if total:
            _fill_within(grid, queries, float(radius), own, offsets, ids)
        return offsets, ids

    @on_inputs_device
    def nearest(self, k, points=None):
        """The ``k`` nearest points (``k`` at least 1) to each query point:
        ``(ids, squared_distances)``, each ``(m, k)``, nearest first, ties by
        index; -1 (and a squared distance of -1) where there are fewer points
        than ``k``. The queries are the points themselves (each leaving itself
        out) unless ``points`` are given."""
        k = check_k(k)
        queries, own = self._queries(points)
        m = int(queries.shape[0])
        ids = tack.empty((m * k,), self.data.id_dtype)
        d2s = tack.empty((m * k,), self.data.dtype)
        if m:
            (_nearest if k <= _PRIVATE_K else _nearest_in_rows)(self.grid(), queries, k, own,
                                                                 ids, d2s)
        return ids.reshape((m, k)), d2s.reshape((m, k))


def check_k(k):
    """``k``, a number of neighbours, as an int: a whole number of at least 1."""
    if not (isinstance(k, (int, np.integer)) and not isinstance(k, bool) and k >= 1):
        raise ValueError(f"k is a whole number of at least 1, not {k!r}")
    return int(k)


def periodic_box(periodic):
    """A periodic box as ``((lower), (upper))``, three floats each, or None: from a
    side (the box from zero), three sides, or the two corners. ``None`` for a side,
    or for both of an axis's corners, leaves the axis open: its lower and upper
    are then both 0 (``periodic_axes``). A box open along every axis is None."""
    if periodic is None:
        return None
    try:
        values = np.asarray(periodic, dtype=object)
        if values.shape not in ((), (3,), (2, 3)):
            raise ValueError
        open_ = np.vectorize(lambda v: v is None, otypes=[bool])(values)
        values = np.where(open_, 0.0, values).astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"a periodic box is a side, three sides or two corners (None "
                         f"for an open axis), not {periodic!r}") from None
    if values.shape in ((), (3,)):
        lower, upper = np.zeros(3), np.broadcast_to(values, (3,))
        axes = ~np.broadcast_to(open_, (3,))
    else:
        lower, upper = values
        if np.any(open_[0] != open_[1]):
            raise ValueError(f"an open axis of a periodic box is None in both corners, "
                             f"not {periodic!r}")
        axes = ~open_[0]
    if not axes.any():
        return None
    if not (np.all(np.isfinite(values)) and np.all(upper[axes] > lower[axes])):
        raise ValueError(f"a periodic box must have positive, finite sides, not {periodic!r}")
    lower, upper = np.where(axes, lower, 0.0), np.where(axes, upper, 0.0)
    return tuple(map(float, lower)), tuple(map(float, upper))


def periodic_axes(box):
    """Which axes a ``periodic_box`` wraps: three booleans (none for None)."""
    if box is None:
        return np.zeros(3, bool)
    return np.asarray(box[1]) > np.asarray(box[0])


def _check_box(box, axes, extent, n):
    """Refuse a periodic side many times the points' extent along it: its bins would
    hold every point in a few, and the points never meet across its faces."""
    if n < 2:
        return
    sides = np.asarray(box[1]) - np.asarray(box[0])
    names = "xyz"
    for a in np.flatnonzero(axes):
        if extent[a] > 0 and sides[a] > _BOX_OVER_POINTS * extent[a]:
            raise ValueError(
                f"the periodic box is {sides[a]:.6g} across along {names[a]}, "
                f"{sides[a] / extent[a]:.3g} times the points' extent there "
                f"({extent[a]:.6g}): the points never meet across its faces. Leave "
                f"{names[a]} open: None for its side (or its corners), e.g. "
                f"periodic=(None, None, side) for z alone")


def cached_point_locator(data, periodic=None):
    """The point locator ``data``'s topology keeps (one, at the default bins), made
    now if it has none or the one it has does not serve ``data`` in that box."""
    topology = data.topology
    locator = topology._point_locator
    if locator is None or not locator.serves(data, periodic):
        locator = PointLocator(data, periodic=periodic)
        topology._point_locator = locator
    return locator
