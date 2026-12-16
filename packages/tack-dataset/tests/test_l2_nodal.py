# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``L2`` fields from values at a producer's own nodes (``tack.dataset.nodal``):
exact for every polynomial of the cell's order, back to the producer's values,
on mixed meshes with an order per cell. The node sets are generic: Tack's
lattices pulled toward the centre, jittered and shuffled, so no node is Tack's."""

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import bases, nodal, shapes

pytestmark = pytest.mark.quick


@pytest.fixture(autouse=True)
def _f64(f64_backend):
    """Compared in f64, on every backend with it."""


#: One straight cell of each shape, on its reference cell (the pyramid's apex over
#: its base's centre).
_CELLS = {
    shapes.Hexahedron: [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    shapes.Tetra: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    shapes.Wedge: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
    shapes.Pyramid: [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]],
}
SOLIDS = list(_CELLS)


def _physical(shape, pc, shift=0.0):
    """Parametric points of the straight cell ``_CELLS[shape]`` (moved ``shift`` along x)
    in the world: the identity but on the pyramid, whose collapsed coordinates
    scale the base toward the apex."""
    pc = np.asarray(pc, np.float64)
    if shape is shapes.Pyramid:
        x, y, t = pc.T
        out = np.stack([(1 - t) * x + t / 2, (1 - t) * y + t / 2, t], axis=1)
    else:
        out = pc.copy()
    out[:, 0] += shift
    return out


def _inside(shape, n, rng):
    """``n`` parametric points well inside a ``shape`` cell."""
    if shape is shapes.Tetra:
        return rng.dirichlet(np.ones(4), n)[:, :3] * 0.9 + 0.025
    if shape is shapes.Wedge:
        return np.c_[rng.dirichlet(np.ones(3), n)[:, :2] * 0.9 + 0.03, rng.random(n) * 0.8 + 0.1]
    return rng.random((n, 3)) * 0.8 + 0.1


def _producer_nodes(shape, order, rng):
    """A generic unisolvent node set of the order-``order`` nodal space: Tack's lattice of
    that space (Bergot's 14 on the order-2 pyramid) pulled toward the centre,
    jittered and shuffled."""
    if order == 0:
        return _inside(shape, 1, rng)
    if shape is shapes.Pyramid and order == 2:
        base = np.array(bases.pyramid_points(2))
    else:
        base = np.array(bases.l2_nodes(shape, order))
    centre = base.mean(axis=0)
    points = centre + 0.85 * (base - centre) + 0.01 * rng.standard_normal(base.shape)
    return points[rng.permutation(len(points))]


def _polynomial(order, rng):
    """A random polynomial of total degree ``order`` in the world's coordinates, as a
    host function of ``(n, 3)`` points."""
    powers = [(a, b, c) for a in range(order + 1) for b in range(order + 1 - a)
              for c in range(order + 1 - a - b)]
    weights = rng.normal(size=len(powers))

    def f(x):
        return sum(w * x[:, 0] ** a * x[:, 1] ** b * x[:, 2] ** c
                   for w, (a, b, c) in zip(weights, powers, strict=True))
    return f


def _disjoint(cells):
    """A mesh of the straight cells ``cells`` (shapes), cell ``i`` moved ``2 i`` along x
    with points of its own, so each point asked for is in one known cell."""
    points, types, connectivity, offsets = [], [], [], [0]
    for i, shape in enumerate(cells):
        corners = np.array(_CELLS[shape], np.float64)
        corners[:, 0] += 2.0 * i
        connectivity.extend(range(len(points), len(points) + len(corners)))
        points.extend(corners.tolist())
        types.append(int(shape.ID))
        offsets.append(len(connectivity))
    topology = td.UnstructuredTopology(np.array(types, np.uint8), np.array(offsets),
                                       np.array(connectivity), num_points=len(points))
    return td.DataSet(topology, np.array(points), dtype=tack.f64)


@pytest.mark.parametrize("shape", [shapes.Line, shapes.Quad, shapes.Hexahedron,
                                   shapes.Triangle, shapes.Tetra, shapes.Wedge,
                                   shapes.Pyramid])
@pytest.mark.parametrize("order", range(6))
def test_the_modes_are_a_basis_of_the_space(shape, order):
    """As many modes as the space has functions, independent, and well conditioned at
    Tack's own nodes (columns scaled to one; equispaced hexahedra of order 5 reach
    113, their segment's 4.8 cubed, where monomials on a tetrahedron reach 3e5)."""
    want = {shapes.Line: order + 1, shapes.Quad: (order + 1) ** 2,
            shapes.Hexahedron: (order + 1) ** 3, shapes.Triangle: (order + 1) * (order + 2) // 2,
            shapes.Tetra: (order + 1) * (order + 2) * (order + 3) // 6,
            shapes.Wedge: (order + 1) ** 2 * (order + 2) // 2,
            shapes.Pyramid: (order + 1) * (order + 2) * (2 * order + 3) // 6}[shape]
    if order == 0:
        points = np.full((1, shape.DIMENSION), 0.25)
    elif shape is shapes.Pyramid and order == 2:
        points = np.array(bases.pyramid_points(2))
    else:
        points = np.array(bases.l2_nodes(shape, order))
    modes = nodal.nodal_modes(shape, order, points)
    assert modes.shape == (want, want)
    modes = modes / np.linalg.norm(modes, axis=0)
    assert np.linalg.cond(modes) < 200


@pytest.mark.parametrize("shape", SOLIDS)
@pytest.mark.parametrize("order", range(6))
def test_polynomials_of_the_order_are_exact(shape, order):
    """A polynomial of degree ``order`` given at the producer's nodes is itself
    everywhere in the cell, as Tack evaluates the field (probe)."""
    rng = np.random.default_rng(10 * order + SOLIDS.index(shape))
    data = _disjoint([shape])
    nodes = _producer_nodes(shape, order, rng)
    f = _polynomial(order, rng)
    field = nodal.from_nodal(data, f(_physical(shape, nodes)), order=order,
                             nodes={shape: {order: nodes}})
    assert isinstance(field.space, td.L2)
    data.fields["u"] = field
    where = _physical(shape, _inside(shape, 60, rng))
    np.testing.assert_allclose(td.probe(data, where).fields["u"].values.numpy(), f(where),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("shape", SOLIDS)
@pytest.mark.parametrize("order", range(6))
def test_back_at_the_producers_nodes(shape, order):
    """Any values at the producer's nodes come back from Tack's field as they were:
    on the order-2 pyramid too, whose 14 functions Tack holds in its 18."""
    rng = np.random.default_rng(100 + 10 * order + SOLIDS.index(shape))
    data = _disjoint([shape, shape, shape])
    nodes = {shape: {order: _producer_nodes(shape, order, rng)}}
    values = rng.normal(size=3 * len(nodes[shape][order]))
    field = nodal.from_nodal(data, values, order=order, nodes=nodes)
    np.testing.assert_allclose(nodal.to_nodal(field, nodes), values, rtol=0, atol=1e-12)


def test_gauss_legendre_hexahedra_are_kept_as_they_are():
    """Hexahedra at Gauss-Legendre points in Tack's order are L2(basis="gauss_legendre")
    and keep the producer's array; in another order they are reordered, exactly."""
    data = td.uniform_grid((4, 3, 3), dtype=tack.f64)
    order = 4
    lattice = np.array(bases.l2_nodes(shapes.Hexahedron, order, "gauss_legendre"))
    values = tack.array(np.random.default_rng(3).normal(size=data.num_cells * len(lattice)))
    field = nodal.from_nodal(data, values, order=order, nodes={"hexahedron": {order: lattice}})
    assert field.space.basis == "gauss_legendre"
    assert field.values is values

    shuffle = np.random.default_rng(4).permutation(len(lattice))
    given = values.numpy().reshape(data.num_cells, -1)[:, shuffle].reshape(-1)
    field = nodal.from_nodal(data, given, order=order,
                             nodes={"hexahedron": {order: lattice[shuffle]}})
    assert field.space.basis == "gauss_legendre"
    np.testing.assert_array_equal(field.values.numpy(), values.numpy())


def test_mixed_shapes_with_an_order_per_cell():
    """Hexahedra, tetrahedra, wedges and pyramids of orders 0 to 5 in one field, each
    cell a polynomial of its own order: each is itself where Tack evaluates it, and
    every value comes back at the producer's nodes."""
    rng = np.random.default_rng(7)
    cells = [shape for shape in SOLIDS for _ in range(6)]
    orders = np.array([p for _ in SOLIDS for p in range(6)])
    keep = rng.permutation(len(cells))
    cells, orders = [cells[k] for k in keep], orders[keep]
    data = _disjoint(cells)
    names = {shapes.Hexahedron: "hexahedron", shapes.Tetra: "tetrahedron",
             shapes.Wedge: "wedge", shapes.Pyramid: "pyramid"}
    named = {shape: {p: _producer_nodes(shape, p, rng) for p in range(6)} for shape in SOLIDS}
    nodes = {names[shape]: per_order for shape, per_order in named.items()}
    # Each cell's polynomial in its own coordinates (the world's less its shift),
    # which keeps the values near one.
    polynomials = [_polynomial(p, rng) for p in orders]
    values = np.concatenate([
        polynomials[c](_physical(shape, named[shape][orders[c]]))
        for c, shape in enumerate(cells)])
    field = nodal.from_nodal(data, values, order=orders, nodes=nodes)
    assert field.space.varies and field.space.basis == "equispaced"
    data.fields["u"] = field

    local = [_physical(shape, _inside(shape, 8, rng)) for shape in cells]
    where = np.concatenate([x + np.array([2.0 * c, 0, 0]) for c, x in enumerate(local)])
    got = td.probe(data, where).fields["u"].values.numpy().reshape(len(cells), 8)
    for c in range(len(cells)):
        np.testing.assert_allclose(got[c], polynomials[c](local[c]), rtol=0, atol=1e-11)
    np.testing.assert_allclose(nodal.to_nodal(field, nodes), values, rtol=0, atol=1e-11)


def test_an_order_per_cell_integrates_exactly():
    """A linear field given at the producer's nodes on hexahedra, tetrahedra, wedges and
    pyramids of orders 1 to 5 integrates to its value at each cell's centroid times
    its volume: integrate's kernels read every (shape, order) of the field."""
    rng = np.random.default_rng(8)
    cells = [shape for shape in SOLIDS for _ in range(5)]
    orders = np.array([p for _ in SOLIDS for p in range(1, 6)])
    data = _disjoint(cells)
    nodes = {shape: {p: _producer_nodes(shape, p, rng) for p in range(1, 6)} for shape in SOLIDS}

    def f(x):
        return 1.0 + 0.5 * x[:, 0] - 2.0 * x[:, 1] + 3.0 * x[:, 2]

    values = np.concatenate([f(_physical(shape, nodes[shape][orders[c]], 2.0 * c))
                             for c, shape in enumerate(cells)])
    data.fields["u"] = nodal.from_nodal(data, values, order=orders, nodes=nodes)
    volume = {shapes.Hexahedron: 1.0, shapes.Tetra: 1 / 6, shapes.Wedge: 0.5,
              shapes.Pyramid: 1 / 3}
    centroid = {shapes.Hexahedron: (0.5, 0.5, 0.5), shapes.Tetra: (0.25, 0.25, 0.25),
                shapes.Wedge: (1 / 3, 1 / 3, 0.5), shapes.Pyramid: (0.5, 0.5, 0.25)}
    exact = sum(volume[shape] * f(np.array([centroid[shape]]) + np.array([2.0 * c, 0, 0]))[0]
                for c, shape in enumerate(cells))
    np.testing.assert_allclose(td.integrate(data, fields=["u"]).values["u"], exact,
                               rtol=1e-13)


def test_vectors():
    """Vector values, as a host (n, 3) array or a Tack vec3 array, convert component by
    component and keep their type."""
    rng = np.random.default_rng(11)
    data = _disjoint([shapes.Tetra, shapes.Pyramid])
    nodes = {shapes.Tetra: {3: _producer_nodes(shapes.Tetra, 3, rng)},
             shapes.Pyramid: {3: _producer_nodes(shapes.Pyramid, 3, rng)}}
    values = rng.normal(size=(20 + 30, 3))
    for given in (values, tack.array(values, dtype=tack.vec3(tack.f64))):
        field = nodal.from_nodal(data, given, order=3, nodes=nodes)
        assert field.values.dtype == tack.vec3(tack.f64)
        np.testing.assert_allclose(nodal.to_nodal(field, nodes), values, rtol=0, atol=1e-12)


def test_shapes_by_class_id_or_name():
    """A shape is its class, its VTK type id or its name, alike."""
    rng = np.random.default_rng(12)
    data = _disjoint([shapes.Wedge])
    points = _producer_nodes(shapes.Wedge, 2, rng)
    values = rng.normal(size=len(points))
    got = [nodal.from_nodal(data, values, order=2, nodes={key: {2: points}}).values.numpy()
           for key in (shapes.Wedge, int(shapes.WEDGE), "wedge")]
    np.testing.assert_array_equal(got[0], got[1])
    np.testing.assert_array_equal(got[0], got[2])


def test_refusals():
    """Nodes missing for a (shape, order) the mesh has, too many or too few, nodes
    that do not determine the space, values of the wrong count, and a tensor basis
    asked for on tetrahedra."""
    rng = np.random.default_rng(13)
    data = _disjoint([shapes.Tetra])
    good = _producer_nodes(shapes.Tetra, 1, rng)
    with pytest.raises(ValueError, match=r"order-1 Tetra cells: give nodes\['tetrahedron'\]\[1\]"):
        nodal.from_nodal(data, np.zeros(4), order=1, nodes={"wedge": {1: np.zeros((6, 3))}})
    with pytest.raises(ValueError, match="has 4 nodes"):
        nodal.from_nodal(data, np.zeros(4), order=1, nodes={"tetrahedron": {1: good[:3]}})
    flat = good.copy()
    flat[:, 2] = 0.1                                    # every node on one plane
    with pytest.raises(ValueError, match="do not determine"):
        nodal.from_nodal(data, np.zeros(4), order=1, nodes={"tetrahedron": {1: flat}})
    with pytest.raises(ValueError, match="hold 4 values, not 5"):
        nodal.from_nodal(data, np.zeros(5), order=1, nodes={"tetrahedron": {1: good}})
    with pytest.raises(ValueError, match="tensor basis"):
        nodal.from_nodal(data, np.zeros(4), order=1, nodes={"tetrahedron": {1: good}},
                         basis="gauss_legendre")
    with pytest.raises(ValueError, match="a shape is one of"):
        nodal.from_nodal(data, np.zeros(4), order=1, nodes={"tet": {1: good}})


def test_integer_interpolation_and_list_orders():
    data = td.uniform_grid((2,))
    nodes = {"line": {1: [[0.25], [0.75]]}}
    field = nodal.from_nodal(data, tack.array(np.array([0, 1], np.int32)),
                             order=[1], nodes=nodes, basis="equispaced")
    np.testing.assert_allclose(field.values.numpy(), [-0.5, 1.5])
    np.testing.assert_allclose(nodal.to_nodal(field, nodes), [0, 1])
    corners = {"line": {1: [[0], [1]]}}
    ints = nodal.from_nodal(data, tack.array(np.array([0, 1], np.int32)),
                            order=1, nodes=corners)
    np.testing.assert_allclose(nodal.to_nodal(ints, nodes), [0.25, 0.75])
    with pytest.raises(ValueError, match="do not determine"):
        nodal.to_nodal(ints, {"line": {1: [[0.5], [0.5]]}})
    for invalid in (-1, 16, 1.5):
        with pytest.raises(ValueError, match="whole number"):
            nodal.from_nodal(data, [0, 1], order=invalid, nodes=nodes)
