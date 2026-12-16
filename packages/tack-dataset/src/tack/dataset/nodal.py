# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``L2`` fields given at a producer's own nodes: a DG solver's solution points.

A solver that stores each cell's values at nodes of its own choosing (Gauss
points, a quadrature rule on simplices, a layered set on pyramids) holds a nodal
Lagrange basis of a space Tack has: ``Q_p`` on segments, quads and hexahedra,
``P_p`` on triangles and tetrahedra, ``P_p(triangle) x P_p(segment)`` on wedges,
and Bergot, Cohen and Duruflé's space on pyramids. `from_nodal` reads such values
into an ordinary `L2` field, one matrix per (shape, order) taking each cell's
values at the producer's nodes to Tack's: exact, since the spaces are the same,
and with an order per cell. `to_nodal` gives a field's values back at the
producer's nodes. On pyramids of order 2 the producer's space is Bergot's (14
functions) and Tack's is VTK's 18-node one, which holds it: the field is the
same, and `to_nodal` gives the 14 values back.

Nodes are given per shape and order as ``(n, d)`` parametric coordinates on
Tack's reference cells, corners in VTK order: ``[0, 1]^d`` for segments, quads and
hexahedra, the unit simplex, the wedge as the unit triangle in ``(x, y)`` times
``[0, 1]`` in ``t``, the pyramid in its collapsed coordinates ``(x, y, t)`` with the
apex at ``t = 1``. Their order is the producer's: a cell's values are in that
order, so a producer copies each cell's block as it is.

The matrices are built from orthogonal modes (Legendre on tensor shapes,
Dubiner's on simplices, Bergot's on pyramids), not monomials, so they stay well
conditioned through order 5 and beyond for any reasonable node set.
"""

import functools

import numpy as np

import tack
from tack import arrays
from tack.dataset import bases, shapes
from tack.dataset.dataset import Field
from tack.dataset.spaces import L2

__all__ = ["from_nodal", "nodal_modes", "to_nodal"]

#: Shape names as the Fides finite-element IR (and VTK) spells them.
_NAMES = {"line": shapes.Line, "triangle": shapes.Triangle, "quad": shapes.Quad,
          "pixel": shapes.Pixel, "tetrahedron": shapes.Tetra, "hexahedron": shapes.Hexahedron,
          "voxel": shapes.Voxel, "wedge": shapes.Wedge, "pyramid": shapes.Pyramid}

#: Above this a node set does not determine its space (a node twice, or nodes on
#: a surface the space's polynomials vanish on).
_SINGULAR = 1e10

#: Tensor families whose lattices `from_nodal` keeps as they are on meshes of
#: tensor shapes alone, most specific first.
_KEPT_FAMILIES = ("gauss_legendre", "gauss_lobatto", "equispaced")


def _name(shape):
    """A shape's IR name (``_NAMES``)."""
    return next(name for name, cls in _NAMES.items() if cls is shape)


def _shape_of(key):
    """A shape class from a class, a VTK cell type id or an IR name."""
    if isinstance(key, type) and issubclass(key, shapes.Shape):
        shape = key
    elif isinstance(key, str):
        if key not in _NAMES:
            raise ValueError(f"a shape is one of {', '.join(_NAMES)}, not {key!r}")
        shape = _NAMES[key]
    else:
        shape = shapes.shape_class(int(key))
    if not (bases.tensor_shape(shape) or bases.simplex_shape(shape) or bases.wedge_shape(shape)
            or shape is shapes.Pyramid):
        raise NotImplementedError(f"nodal bases are on segments, quads, pixels, hexahedra, "
                                  f"voxels, triangles, tetrahedra, wedges and pyramids, not "
                                  f"{shape.__name__} cells")
    return shape


def _legendre(order, u):
    """``P_0 .. P_order`` at ``u``: ``(order + 1, len(u))``."""
    return _jacobi(order, 0.0, u)


def _jacobi(order, a, u):
    """The Jacobi polynomials ``P_0^(a, 0) .. P_order^(a, 0)`` at ``u`` in ``[-1, 1]``:
    ``(order + 1, len(u))``, by their three-term recurrence."""
    u = np.asarray(u, np.float64)
    out = np.empty((order + 1, len(u)))
    out[0] = 1.0
    if order >= 1:
        out[1] = 0.5 * ((a + 2.0) * u + a)
    for n in range(2, order + 1):
        s = 2.0 * n + a
        c1 = 2.0 * n * (n + a) * (s - 2.0)
        c2 = (s - 1.0) * s * (s - 2.0)
        c3 = (s - 1.0) * a * a
        c4 = 2.0 * (n + a - 1.0) * (n - 1.0) * s
        out[n] = ((c2 * u + c3) * out[n - 1] - c4 * out[n - 2]) / c1
    return out


def _ratio(num, den):
    """``num / den``, ``0`` where ``den`` vanishes (where a collapsed coordinate's
    factor is zero, so any value does)."""
    safe = np.abs(den) > 1e-14
    return np.where(safe, num / np.where(safe, den, 1.0), 0.0)


def _triangle_modes(order, x, y):
    """Dubiner's modes on the unit triangle: ``P_i(2u - 1) (1 - y)^i P_j^(2i+1, 0)(2y - 1)``,
    ``u = x / (1 - y)``, ``i + j <= order``; a column a mode."""
    d = 1.0 - y
    a = _legendre(order, 2.0 * _ratio(x, d) - 1.0)
    cols = []
    for i in range(order + 1):
        b = _jacobi(order - i, 2.0 * i + 1.0, 2.0 * y - 1.0)
        for j in range(order - i + 1):
            cols.append(a[i] * d ** i * b[j])
    return cols


def nodal_modes(shape, order, pc):
    """Evaluates an orthogonal basis of a shape's nodal space of an order at points.

    The space is the one a nodal basis of that order spans on the shape. ``Q_p`` is
    spanned by tensor Legendre polynomials on segments, quads, pixels, hexahedra and
    voxels, and ``P_p`` by Dubiner's modes on triangles and tetrahedra. Wedges take a
    triangle's modes times Legendre's. Pyramids take Bergot's,
    ``P_i(2x - 1) P_j(2y - 1) (1 - t)^m P_k^(2m+2, 0)(2t - 1)`` with ``m = max(i, j)``
    and ``k <= order - m``, in collapsed coordinates. `from_nodal` and `to_nodal`
    build their matrices from these modes.

    Parameters
    ----------
    shape : type or int or str
        The shape: its class, its VTK cell type id or its name (``"hexahedron"``,
        ``"tetrahedron"``, ``"wedge"``, ``"pyramid"``, ``"triangle"``, ``"quad"``,
        ``"pixel"``, ``"voxel"``, ``"line"``).
    order : int
        The space's order, at least 0.
    pc : array_like
        ``(n, d)`` parametric points on Tack's reference cell (see the module).

    Returns
    -------
    numpy.ndarray
        ``(n, modes)``, f64: each mode's value at each point.

    Raises
    ------
    ValueError
        If ``shape`` is an unknown name, ``order`` is negative, or ``pc`` has
        other than the shape's dimension of coordinates.
    NotImplementedError
        If ``shape`` is a shape without nodal bases (a vertex, polygon or
        polyhedron, say).
    """
    shape = _shape_of(shape)
    order = int(order)
    if order < 0:
        raise ValueError(f"an order is at least 0, not {order}")
    pc = np.atleast_2d(np.asarray(pc, np.float64))
    if pc.shape[1] != shape.DIMENSION:
        raise ValueError(f"a {shape.__name__}'s parametric points have {shape.DIMENSION} "
                         f"coordinates, not {pc.shape[1]}")
    if bases.tensor_shape(shape):
        per_axis = [_legendre(order, 2.0 * pc[:, a] - 1.0) for a in range(shape.DIMENSION)]
        q = order + 1
        cols = []
        for n in range(q ** shape.DIMENSION):
            col = np.ones(len(pc))
            for a in range(shape.DIMENSION):
                col = col * per_axis[a][(n // q ** a) % q]
            cols.append(col)
    elif shape is shapes.Triangle:
        cols = _triangle_modes(order, pc[:, 0], pc[:, 1])
    elif shape is shapes.Tetra:
        x, y, z = pc.T
        d1, d2 = 1.0 - y - z, 1.0 - z
        a = _legendre(order, 2.0 * _ratio(x, d1) - 1.0)
        v = 2.0 * _ratio(y, d2) - 1.0
        cols = []
        for i in range(order + 1):
            b = _jacobi(order - i, 2.0 * i + 1.0, v)
            for j in range(order - i + 1):
                c = _jacobi(order - i - j, 2.0 * (i + j) + 2.0, 2.0 * z - 1.0)
                for k in range(order - i - j + 1):
                    cols.append(a[i] * d1 ** i * b[j] * d2 ** j * c[k])
    elif shape is shapes.Wedge:
        tri = _triangle_modes(order, pc[:, 0], pc[:, 1])
        layer = _legendre(order, 2.0 * pc[:, 2] - 1.0)
        cols = [t * layer[k] for k in range(order + 1) for t in tri]
    else:
        x, y, t = pc.T
        px = _legendre(order, 2.0 * x - 1.0)
        py = _legendre(order, 2.0 * y - 1.0)
        cols = []
        for i in range(order + 1):
            for j in range(order + 1):
                m = max(i, j)
                q = _jacobi(order - m, 2.0 * m + 2.0, 2.0 * t - 1.0)
                for k in range(order - m + 1):
                    cols.append(px[i] * py[j] * (1.0 - t) ** m * q[k])
    return np.stack(cols, axis=1)


def _count(shape, order):
    """How many functions the order-``order`` nodal space of ``shape`` has."""
    p = int(order)
    if bases.tensor_shape(shape):
        return (p + 1) ** shape.DIMENSION
    if shape is shapes.Triangle:
        return (p + 1) * (p + 2) // 2
    if shape is shapes.Tetra:
        return (p + 1) * (p + 2) * (p + 3) // 6
    if shape is shapes.Wedge:
        return (p + 1) ** 2 * (p + 2) // 2
    return (p + 1) * (p + 2) * (2 * p + 3) // 6


def _target_nodes(shape, order, family):
    """Where Tack's ``L2`` of ``order`` in ``family`` holds a ``shape`` cell's values."""
    if order == 0:
        return None
    return bases.l2_nodes(shape, order, family)


def _lagrange_at(shape, order, nodes, pc):
    """The nodal basis of ``shape`` and ``order`` on ``nodes`` at points ``pc``:
    ``(len(pc), len(nodes))``, through the modes (columns scaled to one, which
    changes nothing but the conditioning). Refuses nodes that do not determine the
    space."""
    vandermonde = nodal_modes(shape, order, nodes)
    norms = np.linalg.norm(vandermonde, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError(f"these nodes do not determine the order-{order} space of a "
                         f"{shape.__name__}")
    scale = 1.0 / norms
    vandermonde = vandermonde * scale
    condition = np.linalg.cond(vandermonde)
    if not np.isfinite(condition) or condition > _SINGULAR:
        raise ValueError(f"these {len(nodes)} nodes do not determine the order-{order} space "
                         f"of a {shape.__name__} (its Vandermonde matrix's condition number "
                         f"is {condition:.3g}): a node is repeated, or they lie on a surface "
                         "its polynomials can vanish on")
    at = nodal_modes(shape, order, pc) * scale
    return np.linalg.solve(vandermonde.T, at.T).T


def _pyramid_quadratic_at(pc):
    """Tack's order-2 pyramid functions (VTK's 18, ``shapes._PYRAMID_QUADRATIC``: tensor
    Bernstein coefficients of degree (2, 2, 3) in collapsed coordinates, times 12)
    at points ``pc``: ``(len(pc), 18)``."""
    from math import comb

    x, y, t = np.atleast_2d(np.asarray(pc, np.float64)).T

    def bern(n, u):
        return np.stack([comb(n, i) * u ** i * (1 - u) ** (n - i) for i in range(n + 1)], axis=1)

    bx, by, bt = bern(2, x), bern(2, y), bern(3, t)
    tensor = (bt[:, :, None, None] * by[:, None, :, None] * bx[:, None, None, :]).reshape(
        len(x), -1)                                     # m = i + 3j + 9l
    table = np.asarray(shapes._PYRAMID_QUADRATIC, np.float64).reshape(18, 36)
    return tensor @ table.T / 12.0


def _permutation(given, target):
    """Where each of ``target``'s nodes is among ``given``'s, if they are the same nodes
    in another order (to 1e-12), else ``None``."""
    if given.shape != target.shape:
        return None
    if np.array_equal(given, target):
        return np.arange(len(target))
    # An order-15 hex has 4096 nodes. Bound temporary storage while
    # matching shuffled lattices, retaining the coordinate-wise tolerance.
    out = np.empty(len(target), np.int64)
    for first in range(0, len(target), 64):
        chunk = target[first:first + 64]
        gap = np.abs(chunk[:, None, :] - given[None, :, :]).max(axis=2)
        match = gap < 1e-12
        if not (match.sum(axis=1) == 1).all():
            return None
        out[first:first + len(chunk)] = match.argmax(axis=1)
    return out if len(set(out.tolist())) == len(out) else None


@functools.lru_cache(maxsize=256)
def _to_tack(shape, order, family, key):
    """The ``(Tack's nodes, given nodes)`` matrix taking a cell's values at the given
    nodes (``key``: their bytes and shape) to Tack's in ``family``, or ``("take",
    indices)`` when Tack's nodes are the given ones in another order."""
    nodes = np.frombuffer(key[0], np.float64).reshape(key[1])
    if order == 0:
        return ("take", np.zeros(1, np.int64))
    target = _target_nodes(shape, order, family)
    found = _permutation(nodes, target)
    if found is not None:
        return ("take", found)
    # On a pyramid of order 2, Bergot's 14 functions at VTK's 18 nodes, whose space
    # holds them: the same field.
    return ("matrix", _lagrange_at(shape, order, nodes, target))


@functools.lru_cache(maxsize=256)
def _from_tack(shape, order, family, key):
    """The ``(given nodes, Tack's nodes)`` matrix giving a cell's values at the given
    nodes from Tack's in ``family``: Tack's basis there."""
    nodes = np.frombuffer(key[0], np.float64).reshape(key[1])
    if order == 0:
        return ("take", np.zeros(len(nodes), np.int64))
    target = _target_nodes(shape, order, family)
    found = _permutation(target, nodes)
    if found is not None:
        return ("take", found)
    # The output nodes must themselves define a basis. A round trip reuses
    # the import plan from the cache.
    _to_tack(shape, order, family, key)
    if shape is shapes.Pyramid and order == 2:
        return ("matrix", _pyramid_quadratic_at(nodes))
    return ("matrix", _lagrange_at(shape, order, target, nodes))


def _node_sets(nodes):
    """``nodes`` (``{shape: {order: (n, d)}}``) as ``{(shape class, order): f64 array}``."""
    if not hasattr(nodes, "items"):
        raise TypeError("nodes are a mapping {shape: {order: (n, d) parametric coordinates}}, "
                        f"not {type(nodes).__name__}")
    out = {}
    for key, per_order in nodes.items():
        shape = _shape_of(key)
        if not hasattr(per_order, "items"):
            raise TypeError(f"{shape.__name__}'s nodes are a mapping {{order: (n, d) "
                            f"array}}, not {type(per_order).__name__}")
        for order, points in per_order.items():
            order = int(order)
            if order < 0:
                raise ValueError(f"an order is at least 0, not {order}")
            points = np.ascontiguousarray(np.asarray(points, np.float64))
            if points.ndim == 1 and shape.DIMENSION == 1:
                points = points[:, None]
            want = _count(shape, order)
            if points.shape != (want, shape.DIMENSION):
                raise ValueError(f"the order-{order} nodal basis of a {shape.__name__} has "
                                 f"{want} nodes of {shape.DIMENSION} coordinates, not an "
                                 f"array of shape {points.shape}")
            out[(shape, order)] = points
    return out


def _complete(sets, pairs):
    """Refuses a (shape, order) of ``pairs`` above order 0 without nodes in ``sets``,
    and gives order 0 its one node."""
    for shape, p in pairs:
        if p > 0 and (shape, p) not in sets:
            raise ValueError(f"no nodes for the order-{p} {shape.__name__} cells: give "
                             f"nodes[{_name(shape)!r}][{p}]")
        if p == 0:
            sets.setdefault((shape, 0), np.full((1, shape.DIMENSION), 0.5))


def _key(points):
    return (points.tobytes(), points.shape)


def _cell_types(topology):
    """Each cell's VTK type, on the host."""
    n = topology.num_cells
    types = getattr(topology, "types", None)
    if types is not None:
        host = np.asarray(arrays.to_host(types)).reshape(-1)
        return host[:n].astype(np.int64) if host.size >= n else np.full(n, int(host[0]))
    present = [g for g in topology.groups() if g.count]
    if len({g.shape for g in present}) > 1:
        raise NotImplementedError("a topology of several shapes without a types array")
    shape = present[0].shape if present else shapes.Hexahedron
    return np.full(n, int(shape.ID), np.int64)


def _cells_and_orders(topology, order):
    """Each cell's shape class id and order (host arrays), and the (shape, order) pairs
    present, sorted."""
    n = topology.num_cells
    types = _cell_types(topology)
    host = np.asarray(order.numpy() if hasattr(order, "numpy") else order)
    if (host.dtype.kind not in "iuf" or not np.all((host >= 0) & (host <= 15))
            or np.any(host != np.trunc(host))):
        raise ValueError("a nodal order must be a whole number from 0 to 15")
    orders = (np.full(n, int(host), np.int64) if host.ndim == 0
              else host.reshape(-1).astype(np.int64))
    if orders.size != n:
        raise ValueError(f"an order per cell: {n} orders, not {orders.size}")
    present = np.unique(types * 16 + orders) if n else np.zeros(0, np.int64)
    return types, orders, [(shapes.shape_class(int(k) // 16), int(k) % 16) for k in present]


def _family(pairs, sets, basis):
    """The family the field is read into: ``basis`` if given, else a tensor family
    whose lattices the given nodes are (meshes of tensor shapes alone), else
    equispaced."""
    if basis is not None:
        if basis not in _KEPT_FAMILIES:
            raise ValueError(f"from_nodal reads into the equispaced, gauss_lobatto or "
                             f"gauss_legendre basis, not {basis!r}")
        if basis != "equispaced" and not all(bases.tensor_shape(s) for s, _ in pairs):
            raise ValueError(f"{basis!r} is a tensor basis: on triangles, tetrahedra, wedges "
                             "and pyramids L2 is equispaced")
        return basis
    if pairs and all(bases.tensor_shape(s) for s, _ in pairs):
        for family in _KEPT_FAMILIES:
            if all(p == 0 or _permutation(sets[(s, p)], bases.l2_nodes(s, p, family))
                   is not None for s, p in pairs):
                return family
    return "equispaced"


def _blocks(counts):
    """Offsets of blocks of ``counts`` values: ``(len(counts) + 1,)`` i64."""
    out = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=out[1:])
    return out


def _host_values(values):
    """``values`` on the host, ``(n,)`` or ``(n, k)``, and the element type to give them
    back in."""
    host = np.asarray(values.numpy() if isinstance(values, tack.Array) else values)
    if host.dtype.kind not in "fiu":
        raise TypeError("nodal values must be real numbers")
    if host.ndim == 1:
        return host, None
    if host.ndim != 2:
        raise ValueError(f"nodal values are (n,) or (n, components), not {host.shape}")
    scalar = tack.f32 if host.dtype == np.float32 else tack.f64
    return host, tack.vec(host.shape[1], scalar)


def from_nodal(data, values, *, order, nodes, basis=None, unit=None):
    """Makes an `L2` field from values at a producer's own nodes, such as a DG solver's.

    The values hold each cell's block, cell after cell, in the producer's node
    order. Each block is read into Tack's `L2` space of the same polynomials,
    exactly. Each (shape, order) takes one matrix, built from orthogonal modes
    (`nodal_modes`), or a reordering where the nodes are Tack's in another order.

    Parameters
    ----------
    data : DataSet or Topology
        The cells the values are on.
    values : array_like or tack.Array
        The values, ``(n,)`` or ``(n, components)`` on the host, or a Tack array
        of scalars or vectors.
    order : int or array_like
        One order for every cell, or one per cell, 0 to 15. Order 0 is one value
        per cell.
    nodes : mapping
        ``{shape: {order: (n, d) array}}``: the producer's nodes for every (shape,
        order) the mesh has above order 0, as parametric coordinates on Tack's
        reference cells (see the module), in the producer's order. A shape is its
        class, its VTK cell type id or its name (``"hexahedron"``,
        ``"tetrahedron"``, ``"wedge"``, ``"pyramid"``, ``"triangle"``, ``"quad"``,
        ``"line"``).
    basis : str, optional
        The field's node family: ``"equispaced"``, ``"gauss_lobatto"`` or
        ``"gauss_legendre"``. The default is the tensor family the nodes already
        are, on a mesh of segments, quads and hexahedra alone, and otherwise
        ``"equispaced"``.
    unit : optional
        The field's unit, as `Field` takes it.

    Returns
    -------
    Field
        The `L2` field, in blocks (``layout="blocks"``).

    Raises
    ------
    ValueError
        If ``values`` does not hold as many values as the cells' nodal bases, a
        (shape, order) of the mesh has no nodes, a node set has the wrong shape or
        does not determine its space, ``basis`` is not one of the three or is a
        tensor family on a mesh with other shapes, or ``order`` gives other than
        one order per cell.
    TypeError
        If ``nodes`` or one of its entries is not a mapping.
    NotImplementedError
        If the mesh has a shape without nodal bases, or several shapes and no
        types array.

    Notes
    -----
    On pyramids of order 2 the producer's space is Bergot's, 14 functions, and
    Tack's is VTK's 18-node space, which holds it. Where the nodes already are
    Tack's in Tack's order (Gauss-Legendre hexahedra, say), a Tack array becomes
    the field's values without a copy. Otherwise the conversion runs on the host
    with NumPy.
    """
    topology = getattr(data, "topology", data)
    n = topology.num_cells
    types, orders, pairs = _cells_and_orders(topology, order)
    sets = _node_sets(nodes)
    _complete(sets, pairs)
    family = _family(pairs, sets, basis)
    # In blocks, as the producer's values are, on every device (a tensor basis of
    # order 3 and up is cell-fastest on a GPU by default).
    space = L2(data, order=orders if np.ndim(order) or hasattr(order, "numpy") else int(order),
               basis=family, layout="blocks")
    counts = np.empty(n, np.int64)
    for shape, p in pairs:
        counts[(types == int(shape.ID)) & (orders == p)] = _count(shape, p)
    given = _blocks(counts)
    if isinstance(values, tack.Array) and len(values.shape) != 1:
        raise ValueError("a Tack array of nodal values must have one scalar or vector per node")
    size = values.size if isinstance(values, tack.Array) else len(values)
    if size != given[-1]:
        raise ValueError(f"these cells' nodal bases hold {int(given[-1])} values, not {size}")
    plans = {pair: _to_tack(pair[0], pair[1], family, _key(sets[pair])) for pair in pairs}
    unchanged = all(kind == "take" and np.array_equal(how, np.arange(len(how)))
                    and _count(s, p) == len(how) for (s, p), (kind, how) in plans.items())
    if unchanged and isinstance(values, tack.Array) and values.size == space.size:
        return Field(space, values.to_device(topology.device), unit=unit)
    host, element = _host_values(values)
    offsets = np.asarray(arrays.to_host(space.offsets)).reshape(-1).astype(np.int64)
    dtype = host.dtype if np.issubdtype(host.dtype, np.floating) else np.float64
    out = np.empty((space.size, *host.shape[1:]), dtype)
    for (shape, p), (kind, how) in plans.items():
        cells = np.flatnonzero((types == int(shape.ID)) & (orders == p))
        rows = given[cells, None] + np.arange(_count(shape, p))[None, :]
        block = host[rows]                                       # (cells, given, ...)
        if kind == "take":
            converted = block[:, how]
        else:
            converted = np.einsum("tg,cg...->ct...", how, block.astype(np.float64))
        width = converted.shape[1]
        out[offsets[cells, None] + np.arange(width)[None, :]] = converted
    device = topology.device
    result = (tack.array(out, device=device) if element is None
              else tack.array(out, dtype=element, device=device))
    return Field(space, result, unit=unit)


def to_nodal(field, nodes):
    """Gives an `L2` field's values at a producer's nodes, as `from_nodal` reads them.

    Parameters
    ----------
    field : Field
        An `L2` field in a Lagrange basis, of one order or an order per cell.
    nodes : mapping
        ``{shape: {order: (n, d) array}}`` as `from_nodal` takes it, for every
        (shape, order) the field has above order 0.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` or ``(n, components)`` on the host: each cell's values in one
        block, cell after cell, in the order of ``nodes``.

    Raises
    ------
    TypeError
        If ``field`` is not an `L2` field, or ``nodes`` or one of its entries is not
        a mapping.
    NotImplementedError
        If the field is in a Bernstein basis, or its mesh has a shape without
        nodal bases.
    ValueError
        If a (shape, order) of the field has no nodes, or a node set has the wrong
        shape or does not determine its space.
    """
    space = field.space
    if not isinstance(space, L2):
        raise TypeError(f"to_nodal reads an L2 field, not one of {space!r}")
    family = space.basis or "gauss_lobatto"
    if family == bases.BERNSTEIN:
        raise NotImplementedError("to_nodal reads Lagrange bases; convert a Bernstein field "
                                  "to its Lagrange companion first")
    topology = space.topology
    n = topology.num_cells
    order = space.cell_keys() if space.varies else space.order
    types, orders, pairs = _cells_and_orders(topology, order)
    sets = _node_sets(nodes)
    _complete(sets, pairs)
    if space.layout == "cells":
        stored = space.blocks(np.asarray(arrays.to_host(field.values)))
        host = stored.reshape((-1, *stored.shape[2:]))
        offsets = np.arange(n + 1, dtype=np.int64) * (space.size // max(n, 1))
    else:
        host = np.asarray(arrays.to_host(field.values))
        offsets = np.asarray(arrays.to_host(space.offsets)).reshape(-1).astype(np.int64)
    counts = np.empty(n, np.int64)
    for shape, p in pairs:
        counts[(types == int(shape.ID)) & (orders == p)] = _count(shape, p)
    given = _blocks(counts)
    dtype = host.dtype if np.issubdtype(host.dtype, np.floating) else np.float64
    out = np.empty((int(given[-1]), *host.shape[1:]), dtype)
    for shape, p in pairs:
        kind, how = _from_tack(shape, p, family, _key(sets[(shape, p)]))
        cells = np.flatnonzero((types == int(shape.ID)) & (orders == p))
        width = int(offsets[cells[0] + 1] - offsets[cells[0]]) if len(cells) else 0
        block = host[offsets[cells, None] + np.arange(width)[None, :]]
        if kind == "take":
            converted = block[:, how]
        else:
            converted = np.einsum("gt,ct...->cg...", how, block.astype(np.float64))
        out[given[cells, None] + np.arange(_count(shape, p))[None, :]] = converted
    return out
