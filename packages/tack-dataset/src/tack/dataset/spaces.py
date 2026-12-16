# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Spaces: where a field's values live, on one topology, and the layout that follows.

A space is constructed on a topology (or a dataset, for its topology) and
parameters, as MFEM's ``FiniteElementSpace`` is on a mesh::

    td.H1(data)                 # one value per point, interpolated linearly
    td.H1(data, order=2)        # quadratic: values on points, edges, quad faces, cells
    td.L2(data)                 # each cell's own corner values: linear DG
    td.L2(data, order=orders)   # an order per cell (0 or 1 here): p-adaptive DG
    td.Constant(data)           # one value per cell
    td.Values(data, "faces")    # one value per face, no basis
    td.SideTraces(data)         # values on each side of each face, at its points

Spaces are interned on their topology: the same kind and parameters on the
same topology is the same object, so fields that share a space share its
layout -- and equality is identity. The topology holds them weakly: a space
holds its topology, and a cycle would keep a dropped dataset's arrays (on a
GPU, its device memory) until Python's cycle collector ran. The layout is what a kernel needs
beyond a field's values to find them:

- ``H1``, order 1: nothing of its own. Its values are the points', found
  through the topology's connectivity.
- ``H1``, order 2: its numbering of values -- the points', then one per
  edge (``edge_base + edge``), one per quad face (``face_dofs``) and one per
  hexahedron (``cell_dofs``) -- built from the derived edges and faces. Its
  views read a cell's through the cell's edge and face ids.
- ``L2``, order 1: ``offsets``, where each cell's values start. An
  unstructured topology's are its connectivity offsets, so they are shared,
  not copied. With an order per cell, the offsets come from a scan of each
  cell's count of values (1 at order 0, its corners at order 1).
- ``Constant`` and ``Values``: nothing; value ``k`` belongs to entity ``k``.

Every space knows ``size``, the number of values a field on it holds, and
``on``, the entities a loop must run over to read it through ``view``.

A space whose cells differ -- an order per cell -- ``varies``: it gives
each cell a key (``cell_keys``, here the order), and ``tack.dataset.for_each``
launches each shape group once per key, with the view ``mixin_for(key)``,
so every launch is specialized as a uniform space's is.
"""

import os
import weakref

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.arrays import CountingArray, size_of
from tack.dataset import bases, ids, shapes, views
from tack.runtime.dispatch import on_inputs_device

__all__ = ["H1", "L2", "Constant", "SideTraces", "Space", "Values"]


class Space:
    """Says where a field's values live, on one topology: what every space has.

    A space has ``topology``, ``size`` (the number of values a field on it
    holds), ``on`` (the entities a loop runs over to read it), a field-view
    ``mixin``, and the layout ``attributes`` that mixin reads. Spaces are
    interned on their topology: the same kind and parameters on the same
    topology make the same object.

    Parameters
    ----------
    where : DataSet or topology
        The topology the space is on, or a dataset, for its topology.
    *args, **kwargs : object
        The space's own parameters.
    """

    on = "cells"
    mixin = None
    #: Spaces with a basis evaluate at parametric coordinates (``value``,
    #: ``parametric_gradient``); the others only give each entity its value.
    interpolated = False

    #: Whether cells differ in how their values are read (``cell_keys``).
    varies = False

    #: Whether a field of this space is continuous across cells, so ``contour``
    #: shares its crossings between them and its surface is watertight (``H1``).
    continuous = False

    #: Whether a field of this space is evaluated where it is read, not stored: an
    #: interpolated space whose view computes the field at the points an algorithm
    #: asks for, by ``value(c, pc)`` and ``corner_value(c, j)`` (and ``value_range(c)``,
    #: a bound on the cell's values, which may be unbounded). Its ``values`` hold
    #: nothing to read. Algorithms that read values rather than the view (the
    #: reductions, ``owned_values``, writers) read ``stored``; filters make it again on
    #: their output with ``rebind``; ``subdivide`` samples it at each lattice point.
    evaluated = False

    #: For an evaluated space: the lattice steps along each cell axis that
    #: ``contour``, ``clip`` and ``threshold`` cut a cell into by default to sample it
    #: (``default_level``), as an ``H1`` field's order does; 1 samples the cell's
    #: corners only.
    default_subdivision = 1

    #: For an evaluated space: the polynomial order along each axis ``integrate``
    #: integrates it exactly to. Its quadrature takes enough points for that order
    #: and the geometry's, so the integral is exact where the field is a polynomial
    #: of at most that order in the reference coordinates, and a quadrature
    #: approximation where it is not. ``None``: ``integrate`` refuses the field.
    integration_order = None

    def rebind(self, field, data):
        """Makes an evaluated space's field again on a filter's output.

        Other spaces' fields are carried by their values and never asked.

        Parameters
        ----------
        field : Field
            A field of this space.
        data : DataSet
            The filter's output.

        Returns
        -------
        Field or None
            ``field`` on ``data``, made again from what the filter carried there,
            or ``None`` when it cannot be (a field it reads was not carried); the
            filter then leaves it out.
        """

    def stored(self, field, data):
        """Gives a field as stored values, for an algorithm that reads values, not the view.

        Parameters
        ----------
        field : Field
            A field of this space, on ``data``.
        data : DataSet
            The dataset.

        Returns
        -------
        Field
            ``field`` itself for a space that stores its values; for an evaluated
            space, its values at the points or cells on ``data``'s device, in a
            space that stores them.
        """
        return field

    def __new__(cls, where, *args, **kwargs):
        topology = getattr(where, "topology", where)
        plain = None if args or kwargs else cls.__dict__.get("_plain")
        if plain is None:
            params = cls._params(*args, **cls._defaults(topology, args, kwargs))
            # An array parameter (an order per cell) is not hashable: the space is
            # one per array object, which it keeps alive, so its id stays unique.
            key = (cls, tuple(sorted((k, ("array", id(v)) if _is_array(v) else v)
                                     for k, v in params.items())))
            # A property of the same name resolves the parameter itself (L2's
            # layout, whose "auto" depends on the device).
            kept = [(name, value) for name, value in params.items()
                    if not isinstance(getattr(cls, name, None), property)]
            if not args and not kwargs:
                # Without parameters the defaults do not depend on the mesh (H1's
                # and L2's basis does only above order 2), so the parameters and
                # key are the class's, worked out once: an AMR hierarchy makes
                # spaces on thousands of topologies.
                type.__setattr__(cls, "_plain", (params, key, kept))
        else:
            params, key, kept = plain
        # Weak references in a plain dict: a WeakValueDictionary costs 20 us to make,
        # once a topology, and an AMR hierarchy has a topology a box. A dead entry
        # stays until its key is asked for again; a topology has a few.
        interned = topology.__dict__.get("_spaces")
        if interned is None:
            interned = topology.__dict__["_spaces"] = {}
        found = interned.get(key)
        space = None if found is None else found()
        if space is None:
            space = super().__new__(cls)
            space.topology = topology
            space.params = dict(params)
            for name, value in kept:
                setattr(space, name, value)
            interned[key] = weakref.ref(space)
        return space

    @classmethod
    def _params(cls):
        return {}

    @classmethod
    def _defaults(cls, topology, args, kwargs):
        """``kwargs`` with the defaults that depend on the mesh filled in."""
        return kwargs

    @property
    def _device(self):
        """Its topology's device, where its layout is made (`on_inputs_device`)."""
        return self.topology._device

    def _rebuilt_on(self, topology):
        """This space on ``topology`` (another dataset's, or this one's moved to
        another device): the same kind and parameters, array parameters copied
        to that topology's device."""
        target = topology.device
        return type(self)(topology, **{k: v.to_device(target) if hasattr(v, "to_device") else v
                                       for k, v in self.params.items()})

    def attributes(self, group=None, dtype=None):
        """Gives the layout a view of this space reads beside the values.

        Parameters
        ----------
        group : DomainGroup, optional
            The group of cells the view is for.
        dtype : tack.ScalarType, optional
            The float type a basis is evaluated in, for the spaces that have
            tables of nodes.

        Returns
        -------
        dict
            The view's attributes, by name.
        """
        return {}

    def extra_mixins(self, group):
        """Gives the mixins a field view of this space needs beyond its own and the storage.

        Parameters
        ----------
        group : DomainGroup
            The group of cells the view is for.

        Returns
        -------
        tuple of type
            The mixins.
        """
        return ()

    def mixin_for(self, key, shape=None):
        """Gives the field-view mixin for cells of one key and shape.

        Parameters
        ----------
        key : object
            The cells' key (``cell_keys``), or ``None`` for a uniform space.
        shape : type, optional
            The cells' shape.

        Returns
        -------
        type
            The mixin.
        """
        return self.mixin

    def cell_keys(self):
        """Gives each cell's key, for a space that ``varies``.

        Returns
        -------
        tack.Array
            An ``i32`` array of each cell's key, by cell id.
        """
        return

    @property
    def size(self):
        raise NotImplementedError

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{type(self).__name__}({args})"


def _needs_reference_cells(space, family):
    reference_cells(space.topology, family)


def reference_cells(topology, what):
    """Refuse ``what`` on a topology whose cells have no reference element --
    polyhedra, polygons and polylines -- rather than let it compile against a
    shape that has no shape functions, or launch over cells it would skip."""
    if not getattr(topology, "reference_cells", True):
        raise NotImplementedError(f"{what} needs a reference element, which polyhedral, "
                                  "polygonal and polyline cells do not have")


def refuse_collapsed_faces(space, faces, what):
    """Refuse ``what`` on a topology with a collapsed face, a cell face that names a
    corner twice (a hexahedron clip wrote): ``faces()`` reads it as the triangle it is,
    and these layouts place a hexahedron's face values as a quadrilateral's. Checked
    once per space."""
    if space.__dict__.get("_collapsed_checked"):
        return
    if faces.num_faces and faces.side_orientation.max() >= views._COLLAPSED_SIDE:
        raise NotImplementedError(
            f"{what} is not supported yet where a cell has a collapsed face (a "
            "hexahedron that names a corner twice, as clip writes one): the face is a "
            "triangle in the face table, whose values this layout places as a "
            "quadrilateral's")
    space._collapsed_checked = True


def _is_array(value):
    return isinstance(value, np.ndarray) or hasattr(value, "numpy")


@tack.kernel
def _table_corners(cells, table, per_cell, corner_node, bad):
    # 1 for a cell whose table row does not put its corners at its points.
    for c in cells:
        e = cells.entity_id(c)
        wrong = 0
        for j in range(cells.NUM_POINTS):
            if table[e * per_cell + corner_node[j]] != cells.point_id(c, j):
                wrong = 1
        bad[e] = wrong


def _checked_table(space):
    """``space``'s element-to-DOF table as ``(table, nodes a cell, size)``: flat, of
    ids on the topology's device, refused unless every cell has the same number of
    nodes, a row of that many, and its corners at its points."""
    from math import comb

    topology = space.topology
    _needs_reference_cells(space, "an element-to-DOF table")
    p = space.order
    counts = set()
    for group in topology.groups():
        if group.count:
            shape = group.shape
            _refuse_bernstein(space, shape)
            if not bases.has_bases(shape):
                raise NotImplementedError(f"an element-to-DOF table is on segments, quads, "
                                          f"pixels, hexahedra, voxels, triangles, tetrahedra "
                                          f"and wedges, not {shape.__name__} cells")
            _refuse_simplex_nodes(space, shape)
            counts.add(comb(p + shape.DIMENSION, shape.DIMENSION) if bases.simplex_shape(shape)
                       else comb(p + 2, 2) * (p + 1) if bases.wedge_shape(shape)
                       else (p + 1) ** shape.DIMENSION)
    if len(counts) > 1:
        raise NotImplementedError("an element-to-DOF table takes cells of one node count")
    per_cell = counts.pop() if counts else 1
    n = topology.num_cells
    dofs = space.dofs
    host = np.asarray(dofs if isinstance(dofs, np.ndarray) else arrays.to_host(dofs)).reshape(-1)
    if host.size != n * per_cell or not np.issubdtype(host.dtype, np.integer):
        raise ValueError(f"dofs is an integer array of {n} rows of {per_cell} nodes, not "
                         f"{host.dtype} of {host.size} values")
    if host.size and host.min() < 0:
        raise ValueError("dofs holds value indices, not negative numbers")
    size = max(int(host.max()) + 1 if host.size else 0, topology.num_points)
    table = tack.empty((max(host.size, 1),), ids.at_least(topology.id_dtype, size),
                       device=topology.device)
    if host.size:
        tack.copyto(table, host.astype(table.dtype.numpy_dtype))
        bad = tack.empty((n,), tack.i32, device=topology.device)
        for group in topology.groups():
            if group.count:
                corners = bases.dof_tables(group.shape, p)[4]
                _table_corners(group.view(), table, per_cell,
                               tack.array(np.asarray(corners, np.int32)), bad)
        if int(bad.numpy().sum()):
            raise ValueError("an element-to-DOF table puts each cell's corners at its points; "
                             f"{int(bad.numpy().sum())} of {n} cells' rows do not")
    return table, per_cell, size


def _only_order_one(family, order):
    if order != 1:
        raise NotImplementedError(
            f"{family} order {order} is not supported yet: its values on edges, faces "
            "and interiors need a cell -> DOF map built from the derived edges and faces")
    return {"order": order}


@tack.kernel
def _face_counts(kinds, per_quad, per_triangle, counts):
    for f in range(kinds.shape[0]):
        counts[f] = per_quad if kinds[f] == shapes.QUAD else (
            per_triangle if kinds[f] == shapes.TRIANGLE else 0)


@tack.kernel
def _count_pyramid_sides(cells, side_face, start, pyramid_sides):
    # How many of each face's sides are a pyramid's triangle faces (local faces 1
    # to 4): 0, 1 or 2.
    for c in cells:
        for f in range(1, 5):
            tack.atomic_add(pyramid_sides, side_face[start + cells.index(c) * 5 + f], 1)


@tack.kernel
def _pyramid_face_values(sides, pyramid_sides, counts):
    # A value at a pyramid's triangle face where every side of it is a pyramid's:
    # two pyramids', or one on the boundary. A face a pyramid shares with a
    # tetrahedron or a wedge holds none, so that both sides' traces are the
    # quadratic of its corners and edges: the pyramid takes the quadratic's value
    # at the centre (views._PyramidCentres).
    for f in range(counts.shape[0]):
        n = pyramid_sides[f]
        if n > 0:
            both = 1 if sides[f][2] < 0 else 2
            counts[f] = 1 if n == both else 0


@tack.kernel
def _pyramid_face_markers(pyramid_sides, counts, face_dofs):
    # A pyramid's triangle face without a value: -(2 + face), so a reader tells it
    # from a face no pyramid has (-1) and can still name the face.
    for f in range(counts.shape[0]):
        if pyramid_sides[f] > 0 and counts[f] == 0:
            face_dofs[f] = -2 - f


@tack.kernel
def _place(counts, slots, base, out):
    for i in range(counts.shape[0]):
        out[i] = base + slots[i] if counts[i] > 0 else -1


@tack.kernel
def _interior_counts(cells, order, counts):
    # Order 2 keeps the quadratic elements' interiors (a hexahedron's and a
    # quad's); order 3 and up, and 2 on a segment (no quadratic element): (p - 1)^d
    # a tensor cell, the nodes strictly inside a simplex ((p - 1)(p - 2) / 2 a
    # triangle, (p - 1)(p - 2)(p - 3) / 6 a tetrahedron). The two agree at order 2
    # wherever both are defined.
    for c in cells:
        n = cells.QUADRATIC_INTERIOR
        if order != 2 or cells.NUM_QUADRATIC == 0:
            n = 1
            if cells.NUM_POINTS == 6:
                # A wedge: the triangle's interior times the segment's.
                n = (order - 1) * (order - 1) * (order - 2) // 2
            elif cells.NUM_POINTS == 5:
                # A pyramid: its lattice of order - 3 (bases.pyramid_nodes).
                n = (order - 1) * (order - 2) * (2 * order - 3) // 6
            elif cells.NUM_POINTS == cells.DIMENSION + 1 and cells.DIMENSION >= 2:
                for k in range(cells.DIMENSION):
                    n = n * (order - 1 - k) // (k + 1)
            else:
                for _ in range(cells.DIMENSION):
                    n *= order - 1
        counts[cells.entity_id(c)] = n


def _default_basis(cls, topology, args, kwargs):
    """``kwargs`` with ``basis`` the mesh's own where it is not given: equispaced
    where the mesh has simplices or wedges, the one family they have above order 2
    (so its quad faces match a hexahedron's), else Gauss-Lobatto."""
    if len(args) > 1 or "basis" in kwargs:
        return kwargs
    order = args[0] if args else kwargs.get("order", 1)
    if _is_array(order):
        # An order per cell: the mesh's family whatever the orders, as at a fixed
        # order above 2 (closed families agree at orders 0 to 2).
        simplicial = any(g.count and (bases.simplex_shape(g.shape) or bases.wedge_shape(g.shape)
                                      or g.shape is shapes.Pyramid)
                         for g in topology.groups())
        return {**kwargs, "basis": "equispaced" if simplicial else "gauss_lobatto"}
    simplicial = any(g.count and (bases.simplex_shape(g.shape) or bases.wedge_shape(g.shape)
                                  or g.shape is shapes.Pyramid)
                     for g in topology.groups()) if int(order) > 2 else False
    return {**kwargs, "basis": "equispaced" if simplicial else "gauss_lobatto"}


def _basis_param(family, order, families, space):
    """``basis`` as a space keeps it: ``None`` where the order makes the families
    agree (at most 2 for the closed node sets, at most 1 for Bernstein's), so equal
    spaces are one."""
    if family not in families:
        raise ValueError(f"{space}'s basis is one of {', '.join(families)}, not {family!r}")
    if family == bases.SERENDIPITY:
        return family                                 # its own space at order 2
    if family in bases.CLOSED and order <= (1 if family == bases.BERNSTEIN else 2):
        return None
    return family


def _basis_tables(space, group, dtype):
    """A tensor basis' arrays for ``group``'s shape: its 1D nodes and weights in
    ``dtype`` (the field's float type) and, for ``H1``, where each node's value
    lives (``bases.dof_tables``)."""
    family = space.basis or "gauss_lobatto"
    key = (group.shape, family, dtype)
    cache = space.__dict__.setdefault("_tables", {})
    if key not in cache:
        def device(values, kind):
            out = tack.empty((len(values),), kind)
            tack.copyto(out, np.asarray(values, kind.numpy_dtype))
            return out

        kind, entity, a, b, corner = bases.dof_tables(group.shape, space.order)
        cache[key] = {"basis_nodes": device(bases.nodes(family, space.order), dtype),
                      "basis_weights": device(bases.weights(family, space.order), dtype),
                      "basis_bernstein": device(bases.bernstein(family, space.order).reshape(-1),
                                                dtype),
                      "node_kind": device(kind, tack.i32), "node_entity": device(entity, tack.i32),
                      "node_a": device(a, tack.i32), "node_b": device(b, tack.i32),
                      "corner_node": device(corner, tack.i32)}
    return cache[key]


def _simplex_tables(space, group, dtype):
    """A simplex basis' arrays for ``group``'s shape: its nodes' integer coordinates
    and Bernstein matrix (``bases.simplex_lattice``, ``simplex_bernstein``) in
    ``dtype``, the 1D nodes along its edges, and where each node's value lives
    (``bases.dof_tables``)."""
    key = (group.shape, "simplex", space.basis, dtype)
    cache = space.__dict__.setdefault("_tables", {})
    if key not in cache:
        def device(values, kind):
            values = np.asarray(values).reshape(-1)
            out = tack.empty((len(values),), kind)
            tack.copyto(out, values.astype(kind.numpy_dtype))
            return out

        kind, entity, a, b, corner = bases.dof_tables(group.shape, space.order)
        cache[key] = {"simplex_ijk": device(bases.simplex_lattice(group.shape, space.order),
                                            tack.i32),
                      "simplex_bernstein": device(
                          np.eye(len(bases.simplex_lattice(group.shape, space.order)))
                          if space.basis == bases.BERNSTEIN else
                          bases.simplex_bernstein(group.shape, space.order), dtype),
                      "node_kind": device(kind, tack.i32), "node_entity": device(entity, tack.i32),
                      "node_a": device(a, tack.i32), "node_b": device(b, tack.i32),
                      "corner_node": device(corner, tack.i32)}
    return cache[key]


def _wedge_tables(space, group, dtype):
    """A wedge basis' arrays: its nodes' integer coordinates and Bernstein matrix
    (``bases.wedge_lattice``, ``wedge_bernstein``) in ``dtype``, and where each node's
    value lives (``bases.dof_tables``)."""
    key = (group.shape, "wedge", space.basis, dtype)
    cache = space.__dict__.setdefault("_tables", {})
    if key not in cache:
        def device(values, kind):
            values = np.asarray(values).reshape(-1)
            out = tack.empty((len(values),), kind)
            tack.copyto(out, values.astype(kind.numpy_dtype))
            return out

        kind, entity, a, b, corner = bases.dof_tables(group.shape, space.order)
        cache[key] = {"wedge_ijk": device(bases.wedge_lattice(space.order), tack.i32),
                      "wedge_bernstein": device(
                          np.eye(len(bases.wedge_lattice(space.order)))
                          if space.basis == bases.BERNSTEIN else
                          bases.wedge_bernstein(space.order), dtype),
                      "node_kind": device(kind, tack.i32), "node_entity": device(entity, tack.i32),
                      "node_a": device(a, tack.i32), "node_b": device(b, tack.i32),
                      "corner_node": device(corner, tack.i32)}
    return cache[key]


def _refuse_simplex_nodes(space, shape):
    """Simplices and wedges above order 2 have equispaced nodes only: any
    other family is refused, with the remedy."""
    _refuse_bernstein(space, shape)
    if (bases.simplex_shape(shape) or bases.wedge_shape(shape)) and space.order > 2 \
            and space.basis not in ("equispaced", bases.BERNSTEIN):
        raise NotImplementedError(
            f"{type(space).__name__} of order {space.order} on {shape.__name__} cells has "
            f"the equispaced basis only (VTK's and gmsh's), not {space.basis!r}: pass "
            "basis=\"equispaced\"")
    if shape is shapes.Pyramid and space.order > 2 and space.basis != "equispaced":
        raise NotImplementedError(
            f"{type(space).__name__} of order {space.order} on Pyramid cells has the "
            f"equispaced basis only, not {space.basis!r}: pass basis=\"equispaced\"")


def _refuse_bernstein(space, shape):
    """Bernstein bases are on the shapes with bases of any order, serendipity on
    those of two and three dimensions: pyramids and cells without a reference
    element are refused."""
    if space.basis == bases.BERNSTEIN and shape is not None and not bases.has_bases(shape):
        raise NotImplementedError(
            f"the Bernstein basis is on segments, quads, pixels, hexahedra, voxels, "
            f"triangles, tetrahedra and wedges, not {shape.__name__} cells")
    if space.basis == bases.SERENDIPITY and shape is not None and (
            not bases.has_bases(shape) or shape.DIMENSION < 2):
        raise NotImplementedError(
            f"serendipity is on quads, pixels, hexahedra, voxels and wedges (and "
            f"triangles and tetrahedra, where it is the full space), not "
            f"{shape.__name__} cells")


def _on_gpu(topology):
    """Whether ``topology`` lives on a GPU, where ``L2``'s ``"auto"`` layout is
    cell-fastest above order 2."""
    return topology.device.type != "cpu"


def _float_type(dtype, device):
    """The float type a basis is evaluated in for values of ``dtype``: theirs if
    floating, else f32 (f64 where the device has it, for 64-bit integers)."""
    if dtype in (tack.f32, tack.f64):
        return dtype
    return tack.f64 if dtype.bits == 64 and device.supports_f64 else tack.f32


class H1(Space):
    """Holds continuous values, shared by the cells around them, interpolated by shape functions.

    Order 1 holds one value per point -- point data; order 2 adds one per
    edge, per quad face and per hexahedron or quad, for the shape's quadratic
    Lagrange functions (tetrahedra, hexahedra, voxels, wedges, triangles,
    quads and pixels). Order 3 and up are on segments, quads, pixels,
    hexahedra and voxels (``tack.dataset.bases``): ``order - 1`` values per
    edge, ``(order - 1)^2`` per quad face and ``(order - 1)^d`` per cell. On
    triangles, tetrahedra and wedges with ``basis="equispaced"`` (VTK's and
    gmsh's) or ``"bernstein"``: ``(order - 1)(order - 2) / 2`` per triangle
    face or triangle, ``(order - 1)(order - 2)(order - 3) / 6`` per
    tetrahedron, ``(order - 1)^2 (order - 2) / 2`` per wedge.

    Parameters
    ----------
    where : DataSet or topology
        The topology the space is on, or a dataset, for its topology.
    order : int, optional
        The order, at least 1 (default 1).
    basis : str, optional
        ``"gauss_lobatto"`` (Lagrange polynomials on Gauss-Lobatto nodes),
        ``"equispaced"`` (on equispaced nodes), which agree up to order 2;
        ``"bernstein"``, the Bernstein polynomials' coefficients rather than
        values at nodes (VTK's Bezier cells; from order 2, on every shape
        here); or ``"serendipity"`` (order 2 alone). By default equispaced
        where the mesh has triangles, tetrahedra or wedges, else Gauss-Lobatto.
    dofs : tack.Array, optional
        From order 2, an element-to-DOF table numbering the values instead of
        by entity, as MFEM and VTK's cell grids store them: an integer array
        of a row per cell (``(num_cells, nodes)``, or flat), each node's value
        index in Tack's node order for the shape (``bases.lattice_ijk``).
        Each cell lists its shared values in its own local order, so the field
        is continuous when the table shares them; a cell's corners must be its
        points, and the space holds as many values as the largest index and
        the points need.

    Raises
    ------
    ValueError
        If ``order`` is below 1, or ``dofs`` is given at order 1.
    TypeError
        If ``dofs`` is not an integer array.
    NotImplementedError
        If ``basis="serendipity"`` is given at an order other than 2 or with
        ``dofs``, or the order or basis is not supported on the mesh's shapes.

    Notes
    -----
    Serendipity is the full order-2 space less its values at quad faces'
    centres and cells' insides, which its functions determine from the
    corners and edges (quad8, hex20, wedge15; the full space on triangles
    and tetrahedra): it stores the points' values, then one per edge, as the
    full space numbers them, and its views read the full space's values. A
    filter's output numbers a table space's values by entity again.
    """

    continuous = True

    on = "points"
    interpolated = True
    basis = None
    dofs = None

    _defaults = classmethod(_default_basis)

    @classmethod
    def _params(cls, order=1, basis="gauss_lobatto", dofs=None):
        order = int(order)
        if order < 1:
            raise ValueError(f"H1's order is at least 1, not {order}")
        if basis == bases.SERENDIPITY and order != 2:
            raise NotImplementedError(f"serendipity is of order 2 (quad8, hex20, wedge15), "
                                      f"not {order}")
        family = _basis_param(basis, order, bases.CLOSED, "H1")
        out = {"order": order} if family is None else {"order": order, "basis": family}
        if dofs is not None and family == bases.SERENDIPITY:
            raise NotImplementedError("serendipity values are numbered by entity, not by a "
                                      "table")
        if dofs is not None:
            if order < 2:
                raise ValueError("an element-to-DOF table numbers values of order 2 and "
                                 "up; order 1's are the points'")
            if not _is_array(dofs):
                raise TypeError(f"dofs is an integer array of a row per cell, not {dofs!r}")
            out["dofs"] = dofs
        return out

    def _table(self):
        """The element-to-DOF table, flat on the topology's device, checked: ``(table,
        nodes a cell, size)``."""
        if "_dof_table" not in self.__dict__:
            self.__dict__["_dof_table"] = _checked_table(self)
        return self.__dict__["_dof_table"]

    @property
    def mixin(self):
        if self.order == 1:
            return views._H1Field
        if self.order == 2 and self.basis != bases.BERNSTEIN and self.dofs is None:
            # Serendipity's views read the full order-2 space's values.
            return (views._SerendipityField if self.basis == bases.SERENDIPITY
                    else views._H1Order2Field)
        return self._tabled(views.of_order(views._H1TensorField, self.order,
                                           self.basis == bases.BERNSTEIN))

    def _tabled(self, mixin):
        """``mixin``, read through the element-to-DOF table if this space has one."""
        return mixin if self.dofs is None else views.with_table(mixin)

    @on_inputs_device
    def _layout(self):
        """Order 2 and up: ``(face_dofs, cell_dofs, size)``, made on first use and kept."""
        if self.dofs is not None:
            raise NotImplementedError(f"{self!r} numbers its values by its table, not by "
                                      "entity: this needs the space numbered by entity")
        if "_order2" not in self.__dict__:
            _needs_reference_cells(self, f"H1 of order {self.order}")
            topology = self.topology
            p = self.order
            for group in topology.groups():
                if not group.count:
                    continue
                _refuse_bernstein(self, group.shape)
                if p == 2 and not self._any_order(group.shape) and not group.shape.NUM_QUADRATIC:
                    raise NotImplementedError(
                        f"H1 order 2 on {group.shape.__name__} cells is not supported yet; "
                        "it is on tetrahedra, hexahedra, voxels, wedges, pyramids, triangles, "
                        "quads and pixels")
                if p > 2 and not (bases.has_bases(group.shape)
                                  or group.shape is shapes.Pyramid):
                    raise NotImplementedError(
                        f"H1 order {p} on {group.shape.__name__} cells is not supported "
                        "yet; orders above 2 are on segments, quads, pixels, hexahedra, "
                        "voxels, triangles, tetrahedra, wedges and pyramids")
                _refuse_simplex_nodes(self, group.shape)
            dims = {g.shape.DIMENSION for g in topology.groups() if g.count}
            edges = topology.edges() if dims - {1} else None
            ne = edges.num_edges if edges is not None else 0
            base = topology.num_points + ne * (p - 1)
            # Only quad faces of solids hold values: a mesh of tetrahedra, triangles
            # or quads needs no faces derived.
            solid = (any(g.count and g.shape.QUADRATIC_FACES for g in topology.groups())
                     if p == 2 else 3 in dims)
            faces = topology.faces() if solid else None
            if faces is not None:
                refuse_collapsed_faces(self, faces, f"H1 of order {p}")
            nf = faces.num_faces if faces is not None else 0
            n = topology.num_cells
            idt = ids.at_least(topology.id_dtype, base + nf * (p - 1) ** 2 + n * (p - 1) ** 3)
            counts = tack.empty((nf,), tack.i32)
            slots = tack.empty((nf,), idt)
            face_dofs = tack.empty((nf,), idt)
            on_faces = 0
            serendipity = self.basis == bases.SERENDIPITY     # corners and edges alone
            if nf:
                _face_counts(faces.kinds, 0 if serendipity else (p - 1) ** 2,
                             (p - 1) * (p - 2) // 2 if p > 2 else 0, counts)
                pyramid_sides = None
                if p == 2 and not serendipity and any(
                        g.count and g.shape is shapes.Pyramid for g in topology.groups()):
                    # VTK's order-2 pyramid has a node at each triangle face's
                    # centre, which no other shape's order 2 has: a value on the
                    # triangle faces between pyramids or on the boundary, and on
                    # those alone: one shared with a tetrahedron or a wedge would
                    # make the field jump there, the other side having no node.
                    pyramid_sides = tack.zeros((nf,), tack.i32)
                    for group in topology.groups():
                        if group.count and group.shape is shapes.Pyramid:
                            _count_pyramid_sides(group.view(), faces.side_face,
                                                 faces.group_starts[group.root], pyramid_sides)
                    _pyramid_face_values(faces.sides, pyramid_sides, counts)
                on_faces = exclusive_scan(counts, slots, nf)
                _place(counts, slots, base, face_dofs)
                if pyramid_sides is not None:
                    _pyramid_face_markers(pyramid_sides, counts, face_dofs)
            counts = tack.zeros((n,), tack.i32)
            for group in topology.groups():
                if group.count and not serendipity:
                    _interior_counts(group.view(), p, counts)
            slots = tack.empty((n,), idt)
            cell_dofs = tack.empty((n,), idt)
            inside = exclusive_scan(counts, slots, n) if n else 0
            if n:
                _place(counts, slots, base + on_faces, cell_dofs)
            self._order2 = (face_dofs, cell_dofs, base + on_faces + inside)
        return self._order2

    @property
    def size(self):
        if self.order == 1:
            return self.topology.num_points
        if self.dofs is not None:
            return self._table()[2]
        return self._layout()[2]

    def __repr__(self):
        args = ", ".join(f"{k}={'<table>' if k == 'dofs' else repr(v)}"
                         for k, v in self.params.items())
        return f"H1({args})"

    def attributes(self, group=None, dtype=None):
        if self.order == 1:
            return {}
        if self.dofs is not None:
            table, per_cell, _ = self._table()
            attributes = {"dof_table": table, "dof_count": per_cell}
            if group is not None:
                dtype = dtype or tack.f32
                shape = group.shape
                attributes.update(_simplex_tables(self, group, dtype)
                                  if bases.simplex_shape(shape) else
                                  _wedge_tables(self, group, dtype)
                                  if bases.wedge_shape(shape) else
                                  _basis_tables(self, group, dtype))
            return attributes
        # Serendipity's views read the full order-2 space's values (_serendipity).
        face_dofs, cell_dofs, _ = (H1(self.topology, order=2)._layout()
                                   if self.basis == bases.SERENDIPITY else self._layout())
        topology = self.topology
        attributes = {"edge_base": topology.num_points, "face_dofs": face_dofs,
                      "cell_dofs": cell_dofs}
        if group is not None:
            root = group.root
            if self._has_edges(group.shape):
                edges = topology.edges()
                attributes.update(side_edge=edges.side_edge, side_sign=edges.side_sign,
                                  edge_start=edges.group_starts[root])
            if self._has_faces(group.shape):
                faces = topology.faces()
                attributes.update(side_face=faces.side_face, side_slot=faces.side_slot,
                                  side_orientation=faces.side_orientation,
                                  face_start=faces.group_starts[root])
            high = self._any_order(group.shape)
            if high and group.shape is shapes.Pyramid:
                attributes.update(_pyramid_h1_tables(self, dtype or tack.f32))
            elif high and bases.simplex_shape(group.shape):
                attributes.update(_simplex_tables(self, group, dtype or tack.f32))
            elif high and bases.wedge_shape(group.shape):
                attributes.update(_wedge_tables(self, group, dtype or tack.f32))
            elif self.order > 2 or (self.order == 2 and bases.tensor_shape(group.shape)):
                # Order 2 on tensor shapes: for a curved geometry's tensor views.
                attributes.update(_basis_tables(self, group, dtype or tack.f32))
        return attributes

    def _has_edges(self, shape):
        return shape.DIMENSION >= 2 if self._any_order(shape) else True

    def _has_faces(self, shape):
        return shape.DIMENSION == 3 if self._any_order(shape) else bool(shape.QUADRATIC_FACES)

    def stored_nodes(self, shape):
        """Gives the lexicographic nodes of a cell whose values the space stores.

        Parameters
        ----------
        shape : type
            The cell's shape; the space is of order 2 or more.

        Returns
        -------
        sequence of int
            All of the shape's nodes, or serendipity's corners and edges.
        """
        if not bases.has_bases(shape):
            self._layout()                        # refuses the shape, with the remedy
        kind = bases.dof_tables(shape, self.order)[0]
        if self.basis == bases.SERENDIPITY:
            return np.flatnonzero(kind <= bases.EDGE).astype(np.int32)
        return np.arange(len(kind), dtype=np.int32)

    def quadratic_count(self, shape):
        """Counts the nodes a view reads on a cell as the shape's own functions.

        Parameters
        ----------
        shape : type
            The cell's shape.

        Returns
        -------
        int
            The corners at order 1; at order 2 all the quadratic nodes, or
            serendipity's corners and edges (the first ones); 0 for spaces read as
            a basis of any order (above order 2, and some at 2).
        """
        if self._any_order(shape):
            raise ValueError(f"{self!r} is read as a basis of any order on {shape.__name__}: "
                             "its nodes are stored_nodes(shape)")
        if self.order == 1:
            return shape.NUM_POINTS
        if self.basis == bases.SERENDIPITY:
            return shape.NUM_POINTS + shape.NUM_EDGES
        return shape.NUM_QUADRATIC

    def _any_order(self, shape):
        """Whether views read this space on ``shape`` cells as a basis of any order --
        above order 2, or at 2 in a Bernstein basis or on a shape with such bases
        but no quadratic functions (the segment) -- not as the quadratic shapes'
        functions."""
        return self.order > 2 or (self.order == 2 and bases.has_bases(shape) and (
            self.basis == bases.BERNSTEIN or self.dofs is not None
            or not shape.NUM_QUADRATIC))

    def mixin_for(self, key, shape=None):
        _refuse_bernstein(self, shape)
        # Polyhedra evaluate in their sub-tetrahedra.
        if shape in (shapes.Polyhedron, shapes.Polygon) and self.order == 1:
            return views._PolyhedralPointField
        if shape is shapes.PolyLine and self.order == 1:
            return views._PolylinePointField
        bernstein = self.basis == bases.BERNSTEIN
        high = shape is not None and self._any_order(shape)
        if high and bases.simplex_shape(shape):
            return self._tabled(views.of_simplex_order(views._H1SimplexField, self.order,
                                                       shape.DIMENSION, bernstein))
        if high and bases.wedge_shape(shape):
            return self._tabled(views.of_wedge_order(views._H1WedgeField, self.order,
                                                     bernstein))
        if high and shape is shapes.Pyramid:
            return self._tabled(views.of_pyramid_order(self.order, h1=True))
        if self.order == 2 and shape is not None and self._any_order(shape):
            return self._tabled(views.of_order(views._H1TensorField, 2, bernstein))
        if self.order == 2 and shape is shapes.Pyramid:
            return views._H1PyramidField
        return self.mixin

    def extra_mixins(self, group):
        if self.order == 1 or self.dofs is not None:
            # A table numbers the values itself: no edges or faces to read.
            return ()
        shape = group.shape
        incidence = ((views._EdgeIncidence,) if self._has_edges(shape) else ()) + \
            ((views._FaceIncidence,) if self._has_faces(shape) else ())
        if self.order == 2 and not self._any_order(shape):
            return (*incidence, views.quadratic_faces(shape))
        if bases.simplex_shape(shape):
            return (*incidence, *views.simplex_mixins(shape))
        if bases.wedge_shape(shape) or shape is shapes.Pyramid:
            return (*incidence, *views.wedge_mixins(shape))      # quad and triangle faces
        return (*incidence, *views.tensor_mixins(shape))


@tack.kernel
def _l2_counts(cells, orders, gauss_legendre, counts):
    # An order per cell: 1 value at order 0, the corners at order 1 (a closed basis),
    # else the cell's nodes at its order, as _tensor_counts counts them.
    for c in cells:
        e = cells.entity_id(c)
        order = orders[e]
        n = 1
        if order == 1 and gauss_legendre == 0:
            n = cells.NUM_POINTS
        elif order >= 1:
            if cells.NUM_POINTS == 6:
                n = (order + 1) * (order + 2) // 2 * (order + 1)       # a wedge
            elif cells.NUM_POINTS == 5 and order == 2:
                n = 18                                             # a pyramid, order 2
            elif cells.NUM_POINTS == 5:
                n = (order + 1) * (order + 2) * (2 * order + 3) // 6     # a pyramid, Bergot's
            elif cells.NUM_POINTS == cells.DIMENSION + 1 and cells.DIMENSION >= 2:
                for k in range(cells.DIMENSION):
                    n = n * (order + 1 + k) // (k + 1)
            else:
                for _ in range(cells.DIMENSION):
                    n *= order + 1
        counts[e] = n


def _blocks_only(shape):
    """Whether L2 on ``shape`` is stored in blocks only: no tensor basis to lay out
    cell-fastest (triangles, tetrahedra, wedges, pyramids)."""
    return bases.simplex_shape(shape) or bases.wedge_shape(shape) or shape is shapes.Pyramid


def _pyramid_high(space, shape):
    """Whether ``space`` (an L2 of a basis) is the pyramid space of order 3 and up on
    ``shape`` (``views._L2PyramidOrderField``); its nodes are equispaced only, which
    ``_refuse_simplex_nodes`` says with the remedy."""
    return shape is shapes.Pyramid and space.order >= 3


def _pyramid_tables(space, dtype):
    """The order-3-and-up pyramid's nodes and its functions' Bernstein coefficients
    (``bases.pyramid_nodes``, ``pyramid_bernstein``) as device arrays in ``dtype``."""
    key = ("pyramid", space.order, dtype)
    cache = space.__dict__.setdefault("_tables", {})
    if key not in cache:
        def device(values):
            values = np.ascontiguousarray(values).reshape(-1)
            out = tack.empty((len(values),), dtype)
            tack.copyto(out, values.astype(dtype.numpy_dtype))
            return out

        _, points = bases.pyramid_nodes(space.order)
        cache[key] = {"pyramid_points": device(points),
                      "pyramid_coefficients": device(bases.pyramid_bernstein(space.order))}
    return cache[key]


def _pyramid_h1_tables(space, dtype):
    """An ``H1`` pyramid of order 3 and up: ``_pyramid_tables`` and where each node's
    value lives (``bases.dof_tables``)."""
    key = ("pyramid h1", space.order, dtype)
    cache = space.__dict__.setdefault("_tables", {})
    if key not in cache:
        def device(values, kind):
            values = np.asarray(values).reshape(-1)
            out = tack.empty((len(values),), kind)
            tack.copyto(out, values.astype(kind.numpy_dtype))
            return out

        kind, entity, a, b, corner = bases.dof_tables(shapes.Pyramid, space.order)
        cache[key] = {**_pyramid_tables(space, dtype),
                      "node_kind": device(kind, tack.i32), "node_entity": device(entity, tack.i32),
                      "node_a": device(a, tack.i32), "node_b": device(b, tack.i32),
                      "corner_node": device(corner, tack.i32)}
    return cache[key]


def _pyramid_order2(space, shape):
    """Whether ``space`` (an L2 of a basis) is VTK's order-2 pyramid on ``shape``: order 2
    in a Lagrange basis whose nodes there are the corners and middles (Gauss-Lobatto's
    are at order 2; Gauss-Legendre's are not, and Bernstein is refused elsewhere)."""
    return (shape is shapes.Pyramid and space.order == 2
            and space.basis in (None, "gauss_lobatto", "equispaced"))


@tack.kernel
def _tensor_counts(cells, order, counts):
    # (p + 1)^d a tensor cell's nodes, C(p + d, d) a simplex's.
    for c in cells:
        n = 1
        if cells.NUM_POINTS == 6:
            n = (order + 1) * (order + 2) // 2 * (order + 1)       # a wedge
        elif cells.NUM_POINTS == 5 and order == 2:
            n = 18                                                 # a pyramid, order 2
        elif cells.NUM_POINTS == 5:
            n = (order + 1) * (order + 2) * (2 * order + 3) // 6     # a pyramid, Bergot's
        elif cells.NUM_POINTS == cells.DIMENSION + 1 and cells.DIMENSION >= 2:
            for k in range(cells.DIMENSION):
                n = n * (order + 1 + k) // (k + 1)
        else:
            for _ in range(cells.DIMENSION):
                n *= order + 1
        counts[cells.entity_id(c)] = n


@tack.kernel
def _set_last(offsets, n, total):
    for i in range(1):
        offsets[n] = total


class L2(Space):
    """Holds discontinuous values: each cell's own, at ``offsets[cell]``.

    Order 1 holds a value at each of the cell's corners -- a linear DG field
    -- and order 0 one value per cell. Order 2 and up, or
    ``basis="gauss_legendre"`` at any order from 1, are on segments, quads,
    pixels, hexahedra and voxels (``tack.dataset.bases``): ``(order + 1)^d``
    values a cell in node order, the first axis fastest; and from order 2 on
    triangles, tetrahedra and wedges with ``basis="equispaced"`` or
    ``"bernstein"``: each cell's values at its lattice's nodes
    (``bases.lattice_ijk``), always in blocks.

    Parameters
    ----------
    where : DataSet or topology
        The topology the space is on, or a dataset, for its topology.
    order : int or tack.Array, optional
        One order for every cell, at least 0 (default 1), or an array of one
        per cell (p-adaptive, orders 0 to 15), read when the space is made:
        each cell is then read as the space of its order is (``at_order``), in
        the one ``basis``, its values in blocks at ``offsets[c]``.
    basis : str, optional
        ``"gauss_lobatto"``, ``"equispaced"`` or ``"gauss_legendre"``
        (Lagrange polynomials on those nodes) or ``"bernstein"`` (the
        Bernstein polynomials' coefficients). By default equispaced where the
        mesh has triangles, tetrahedra or wedges, else Gauss-Lobatto.
    layout : str, optional
        How a tensor basis' values are stored: ``"blocks"``, each cell's
        together (value ``n`` of cell ``c`` at ``offsets[c] + n``: MFEM's and
        VTK cell grids' layout), ``"cells"``, cell-fastest
        (``n * num_cells + c``, so neighbouring GPU threads read neighbouring
        values), or ``"auto"`` (default): ``"cells"`` for a tensor basis of
        order 3 or more on a GPU and ``"blocks"`` otherwise, read from the
        topology's device.

    Raises
    ------
    ValueError
        If ``order`` is below 0, or ``basis`` or ``layout`` is not one of the
        above, or a cell-fastest layout is asked of corner values or an order
        per cell.

    Notes
    -----
    ``layout="auto"`` is read from the topology's device, so moving a field to
    another device may change it (``to_device`` transposes). The environment
    variable ``TACK_L2_LAYOUT`` (``cells`` or ``blocks``) overrides ``"auto"``
    for tensor bases. Corner values (order 0 and 1) and an order per cell are
    always blocks.
    """

    interpolated = True
    basis = None
    LAYOUTS = ("auto", "blocks", "cells")

    _defaults = classmethod(_default_basis)

    @classmethod
    def _params(cls, order=1, basis="gauss_lobatto", layout="auto"):
        if layout not in cls.LAYOUTS:
            raise ValueError(f"L2's layout is one of {', '.join(cls.LAYOUTS)}, not {layout!r}")
        if _is_array(order):
            if basis not in bases.FAMILIES or basis == bases.SERENDIPITY:
                raise ValueError(f"L2's basis is one of gauss_lobatto, equispaced, "
                                 f"gauss_legendre or bernstein, not {basis!r}")
            if layout == "cells":
                raise ValueError("an order per cell has no common stride: its layout is "
                                 "blocks")
            return {"order": order, "basis": basis}
        order = int(order)
        if order < 0:
            raise ValueError(f"L2's order is at least 0, not {order}")
        if basis == bases.SERENDIPITY:
            raise ValueError("serendipity is an H1 basis (shared corners and edges); L2's "
                             "basis is gauss_lobatto, equispaced, gauss_legendre or "
                             "bernstein")
        family = _basis_param(basis, order, bases.FAMILIES, "L2")
        if order == 0:
            family = None                   # one value at the center, whatever the basis
        tensor = order >= 2 or family == "gauss_legendre"
        if layout == "cells" and not tensor:
            raise ValueError("corner values (order 0 and 1) are stored in blocks; a "
                             "cell-fastest layout is for tensor bases")
        out = {"order": order} if family is None else {"order": order, "basis": family}
        if layout != "auto" and tensor:
            out["layout"] = layout
        return out

    @property
    def layout(self):
        """Gives how this space stores a cell's values, ``"blocks"`` or ``"cells"``."""
        asked = self.params.get("layout", "auto")
        if not self.tensor:
            return "blocks"
        if asked == "cells" and any(g.count and _blocks_only(g.shape)
                                    for g in self.topology.groups()):
            raise ValueError("a cell-fastest layout is for tensor bases; L2 on triangles, "
                             "tetrahedra, wedges and pyramids is stored in blocks")
        if asked != "auto":
            return asked
        forced = os.environ.get("TACK_L2_LAYOUT", "")
        if forced:
            if forced not in ("blocks", "cells"):
                raise ValueError(f"TACK_L2_LAYOUT is blocks or cells, not {forced!r}")
            return forced if self._uniform() else "blocks"
        return "cells" if _on_gpu(self.topology) and self.order >= 3 and self._uniform() \
            else "blocks"

    def _uniform(self):
        """Whether every cell holds as many values of a tensor basis: cells of one
        dimension, none a simplex (cell-fastest is for tensor bases)."""
        groups = [g for g in self.topology.groups() if g.count]
        return (len({g.shape.DIMENSION for g in groups}) <= 1
                and not any(_blocks_only(g.shape) for g in groups))

    def _per_cell(self, what):
        """The number of values every cell holds, for ``what`` (``indices``,
        ``blocks``), which give a row a cell: cells holding different numbers (a
        mixed mesh, an order per cell) are refused, with where to read them."""
        n = self.topology.num_cells
        offsets = np.asarray(arrays.to_host(self.offsets)).reshape(-1)
        counts = np.unique(np.diff(offsets[:n + 1]))
        if counts.size > 1:
            raise ValueError(
                f"{what} gives a row of values a cell, but these cells hold "
                f"{', '.join(map(str, counts))} values: read space.offsets instead, cell "
                "c's values at offsets[c]:offsets[c + 1]")
        return self.size // max(n, 1)

    def indices(self):
        """Gives where each cell's values are in this space's values.

        Returns
        -------
        numpy.ndarray
            A host ``(num_cells, values a cell)`` array: the index of each cell's
            value ``n``.

        Notes
        -----
        Every cell must hold the same number of values; on a mixed mesh read
        ``offsets``.
        """
        n = self.topology.num_cells
        per_cell = self._per_cell("indices()")
        if self.layout == "cells":
            return np.arange(per_cell)[None, :] * n + np.arange(n)[:, None]
        offsets = np.asarray(arrays.to_host(self.offsets)).reshape(-1)
        return offsets[:n, None] + np.arange(per_cell)[None, :]

    def blocks(self, values):
        """Gives a field's values cell by cell, in node order, whatever the layout.

        Parameters
        ----------
        values : numpy.ndarray
            A host array of a field of this space.

        Returns
        -------
        numpy.ndarray
            The values as ``(num_cells, values a cell, ...)``.

        Notes
        -----
        Blocks of one size only (a tensor basis, or corner values of one shape);
        on a mixed mesh read ``offsets``.
        """
        values = np.asarray(values)
        n = self.topology.num_cells
        per_cell = self._per_cell("blocks()")
        if self.layout == "cells":
            return np.moveaxis(values.reshape((per_cell, n, *values.shape[1:])), 0, 1)
        return values.reshape((n, per_cell, *values.shape[1:]))

    @property
    def varies(self):
        return _is_array(self.order)

    @property
    def tensor(self):
        """Tells whether the cells' values are a tensor basis' nodes, not their corners."""
        return not self.varies and (self.order >= 2 or self.basis == "gauss_legendre")

    @property
    def mixin(self):
        if self.tensor:
            cells = self.layout == "cells"
            return views.of_order(views._L2CellsField if cells else views._L2TensorField,
                                  self.order, self.basis == bases.BERNSTEIN)
        return views._L2Field

    def at_order(self, order):
        """Gives the space this one, with an order per cell, reads its cells of one order as.

        Its views and tables read those cells; their values are at this space's
        ``offsets``.

        Parameters
        ----------
        order : int
            The order.

        Returns
        -------
        L2
            The space of that order in the same basis, in blocks.
        """
        return L2(self.topology, order=int(order), basis=self.basis or "gauss_lobatto",
                  layout="blocks")

    def orders(self):
        """Gives the orders its cells have.

        Returns
        -------
        list of int
            The one order, or each order present, sorted.
        """
        if not self.varies:
            return [self.order]
        if "_present" not in self.__dict__:
            self._present = sorted(set(np.asarray(arrays.to_host(self.cell_keys()))
                                       .reshape(-1).tolist()))
        return self._present

    @property
    def max_order(self):
        """Gives the highest order of its cells (0 for a mesh without cells)."""
        present = self.orders()
        return max(present) if present else 0

    def mixin_for(self, key, shape=None):
        if self.varies:
            return self.at_order(key).mixin_for(None, shape)
        _refuse_bernstein(self, shape)
        bernstein = self.basis == bases.BERNSTEIN
        if self.tensor and bases.simplex_shape(shape):
            return views.of_simplex_order(views._L2SimplexField, self.order, shape.DIMENSION,
                                          bernstein)
        if self.tensor and bases.wedge_shape(shape):
            return views.of_wedge_order(views._L2WedgeField, self.order, bernstein)
        if self.tensor and shape is shapes.Pyramid and self.order >= 3:
            return views.of_pyramid_order(self.order)
        if self.tensor and shape is shapes.Pyramid:
            return views._L2PyramidField
        if self.tensor:
            return self.mixin
        order = key if self.varies else self.order
        return views._L2Order0Field if order == 0 else views._L2Field

    @on_inputs_device
    def cell_keys(self):
        """Gives each cell's order, for a space with an order per cell.

        Returns
        -------
        tack.Array
            An ``i32`` array, by cell id.
        """
        if not self.varies:
            return None
        if "_orders" not in self.__dict__:
            host = self.order.numpy() if hasattr(self.order, "numpy") else self.order
            host = np.asarray(host).reshape(-1)
            if host.shape[0] != self.topology.num_cells:
                raise ValueError(f"an order per cell: {self.topology.num_cells} orders, "
                                 f"not {host.shape[0]}")
            if host.size and not np.issubdtype(host.dtype, np.integer):
                # A fraction (or NaN) would pass the range check and be cast away.
                whole = np.asarray(host, np.float64)
                bad = whole[whole != np.trunc(whole)]
                if bad.size:
                    raise ValueError(f"an order per cell is a whole number from 0 to 15, "
                                     f"not {sorted(set(bad.tolist()))[:5]}")
            if host.size and (host.min() < 0 or host.max() > 15):
                bad = sorted(set(host.tolist()) - set(range(16)))
                raise ValueError(f"an order per cell is 0 to 15, not {bad}")
            orders = tack.empty(host.shape, tack.i32)
            if host.size:
                tack.copyto(orders, host.astype(np.int32))
            self._orders = orders
        return self._orders

    @on_inputs_device
    def _layout(self):
        """``(offsets, size)``, made on first use and kept."""
        if "_offsets" not in self.__dict__:
            _needs_reference_cells(self, "L2")
            topology = self.topology
            n = topology.num_cells
            if self.varies:
                orders = self.cell_keys()
                self._check_orders()
                counts = tack.empty((n,), tack.i32)
                legendre = int(self.basis == "gauss_legendre")
                for group in topology.groups():
                    if group.count:
                        _l2_counts(group.view(), orders, legendre, counts)
                most = self.max_order + 1
                offsets = tack.empty((n + 1,), ids.at_least(topology.id_dtype, most ** 3 * n))
                size = exclusive_scan(counts, offsets, n) if n else 0
                _set_last(offsets, n, size)
                self._offsets, self._size = offsets, int(size)
            elif self.tensor:
                for group in topology.groups():
                    if group.count and not (bases.tensor_shape(group.shape) or (
                            (bases.simplex_shape(group.shape) or bases.wedge_shape(group.shape))
                            and self.order >= 2) or _pyramid_order2(self, group.shape)
                            or _pyramid_high(self, group.shape)):
                        raise NotImplementedError(
                            f"{self!r} on {group.shape.__name__} cells is not supported "
                            "yet; it is on segments, quads, pixels, hexahedra and voxels, "
                            "from order 2 on triangles, tetrahedra and wedges, and on "
                            "pyramids at order 2 and, equispaced, from order 3")
                    if group.count:
                        _refuse_simplex_nodes(self, group.shape)
                counts = tack.empty((n,), tack.i32)
                for group in topology.groups():
                    if group.count:
                        _tensor_counts(group.view(), self.order, counts)
                offsets = tack.empty((n + 1,), ids.at_least(topology.id_dtype,
                                                            (self.order + 1) ** 3 * n))
                size = exclusive_scan(counts, offsets, n) if n else 0
                _set_last(offsets, n, size)
                self._offsets, self._size = offsets, int(size)
            elif self.order == 0:
                # A ramp, computed where it is read rather than stored.
                self._offsets = CountingArray(n + 1, dtype=topology.id_dtype)
                self._size = n
            elif hasattr(topology, "offsets"):
                self._offsets = topology.offsets          # the connectivity's: shared
                self._size = int(size_of(topology.connectivity))
            else:
                k = topology.groups()[0].shape.NUM_POINTS
                dtype = ids.at_least(topology.id_dtype, n * k)
                self._offsets = CountingArray(n + 1, 0, k, dtype=dtype)    # k values a cell
                self._size = n * k
        return self._offsets, self._size

    def _check_orders(self):
        """An order per cell: each shape's orders as the space of that order takes
        them, refused as it refuses them."""
        from tack.dataset.dataset import _subgroups

        for group in self.topology.groups():
            if not group.count:
                continue
            for sub in _subgroups(group, (self,)):
                fixed = self.at_order(sub.keys[self])
                if not fixed.tensor:
                    continue
                shape = group.shape
                if not (bases.tensor_shape(shape) or (
                        (bases.simplex_shape(shape) or bases.wedge_shape(shape))
                        and fixed.order >= 2) or _pyramid_order2(fixed, shape)
                        or _pyramid_high(fixed, shape)):
                    raise NotImplementedError(
                        f"{fixed!r} on {shape.__name__} cells (an order per cell) is not "
                        "supported yet; it is on segments, quads, pixels, hexahedra and "
                        "voxels, from order 2 on triangles, tetrahedra and wedges, and on "
                        "pyramids at order 2 and, equispaced, from order 3")
                _refuse_simplex_nodes(fixed, shape)

    @property
    def offsets(self):
        """Gives where each cell's values start.

        Value ``j`` of cell ``c`` is value ``offsets[c] + j``, and
        ``offsets[num_cells]`` is ``size``.
        """
        return self._layout()[0]

    @property
    def size(self):
        return self._layout()[1]

    def attributes(self, group=None, dtype=None):
        attributes = {"offsets": self.offsets}
        space = self
        if self.varies and group is not None and self in group.keys:
            space = self.at_order(group.keys[self])   # its tables, these offsets
        if space.tensor and group is not None and bases.simplex_shape(group.shape):
            attributes.update(_simplex_tables(space, group, dtype or tack.f32))
        elif space.tensor and group is not None and bases.wedge_shape(group.shape):
            attributes.update(_wedge_tables(space, group, dtype or tack.f32))
        elif (space.tensor and group is not None and group.shape is shapes.Pyramid
              and space.order >= 3):
            attributes.update(_pyramid_tables(space, dtype or tack.f32))
        elif space.tensor and group is not None and group.shape is shapes.Pyramid:
            pass                       # its functions are the shape's: no tables
        elif space.tensor and group is not None:
            attributes.update(_basis_tables(space, group, dtype or tack.f32))
        if self.layout == "cells":
            attributes["layout_cells"] = self.topology.num_cells
        return attributes

    def __repr__(self):
        if self.varies:
            closed = self.basis in (None, "gauss_lobatto")
            return "L2(order=per cell)" if closed else f"L2(order=per cell, basis={self.basis!r})"
        return super().__repr__()


class Constant(Space):
    """Holds one value per cell (``L2`` of order 0): cell data.

    Parameters
    ----------
    where : DataSet or topology
        The topology the space is on, or a dataset, for its topology.
    """

    mixin = views._ConstantField
    interpolated = True

    def mixin_for(self, key, shape=None):
        no_reference = (shapes.Polyhedron, shapes.Polygon, shapes.PolyLine)
        return views._PolyhedralCellField if shape in no_reference else self.mixin

    @property
    def size(self):
        return self.topology.num_cells


class Values(Space):
    """Holds one value per entity -- point, edge, face or cell -- with no basis.

    The values are data about the entity, not a function to interpolate.

    Parameters
    ----------
    where : DataSet or topology
        The topology the space is on, or a dataset, for its topology.
    on : str
        ``"points"``, ``"edges"``, ``"faces"`` or ``"cells"``.
    oriented : bool, optional
        On faces, whether the value is measured along the face's stored normal
        (out of its side 0): a normal flux or velocity component, as MPAS's
        ``normalVelocity`` or ``upwind_flux``'s output. Turning a face around
        -- as ``threshold`` must when it keeps only a face's side-1 cell --
        negates it. Default false: a plain face value (an area, an id, a
        quality) is left alone.

    Raises
    ------
    ValueError
        If ``on`` is none of the four, or ``oriented`` is asked off faces.
    """

    mixin = views._ValuesField

    @classmethod
    def _params(cls, on, oriented=False):
        if on not in ("points", "edges", "faces", "cells"):
            raise ValueError(f"values live on points, edges, faces or cells, not {on!r}")
        if oriented and on != "faces":
            raise ValueError("only values on faces are oriented, along the face's normal")
        return {"on": on, "oriented": bool(oriented)}

    @property
    def size(self):
        topology = self.topology
        return {"points": lambda: topology.num_points,
                "cells": lambda: topology.num_cells,
                "faces": lambda: topology.faces().num_faces,
                "edges": lambda: topology.edges().num_edges}[self.on]()


class SideTraces(Space):
    """Holds values on each side of each face, at the face's points.

    Each face holds, for each of its sides, a value at each of its points (in
    the face's own row) -- a field's trace from each cell onto the face,
    MFEM's double-valued face E-vector. Laid out
    ``(face * 2 + side) * 4 + point``, triangles leaving the fourth slot
    unused and boundary faces side 1. ``tack.dataset.algorithms.traces``
    fills one from any field with a basis.

    Parameters
    ----------
    where : DataSet or topology
        The topology the space is on, or a dataset, for its topology.
    """

    on = "faces"
    mixin = views._SideTracesField
    interpolated = True
    #: Values per face: two sides of at most four points.
    PER_FACE = 8

    @property
    def size(self):
        return self.topology.faces().num_faces * self.PER_FACE
