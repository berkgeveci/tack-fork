# SPDX-License-Identifier: BSD-3-Clause
"""CPU float64 experiment. Run with python quad.py in the fenicsx-tack environment."""

from time import perf_counter

import basix
import basix.ufl
import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI

import tack


@tack.func
def legendre(i, t):
    """Normalized shifted Legendre polynomial of degree 0, 1, or 2."""
    z = 2.0 * t - 1.0
    value = z * 0.0 + 1.0
    if i == 1:
        value = 1.7320508075688772 * z
    if i == 2:
        value = 2.23606797749979 * (1.5 * z * z - 0.5)
    return value


@tack.kernel
def orient(raw, connectivity, codes, transforms, oriented):
    for cell in range(codes.shape[0]):
        for i in range(connectivity.shape[1]):
            value = tack.f64(0.0)
            for j in range(connectivity.shape[1]):
                value += transforms[codes[cell], i, j] * raw[connectivity[cell, j]]
            oriented[cell, i] = value


@tack.kernel
def contract(oriented, basis, modal):
    for cell in range(oriented.shape[0]):
        for j in range(basis.shape[1]):
            value = tack.f64(0.0)
            for i in range(basis.shape[0]):
                value += oriented[cell, i] * basis[i, j]
            modal[cell, j] = value


@tack.func
def jacobian_column(geometry, cell, axis, i, j, weight):
    low = geometry[cell, i, axis] - geometry[cell, 0, axis]
    high = geometry[cell, 3, axis] - geometry[cell, j, axis]
    return (1.0 - weight) * low + weight * high


@tack.func
def physical(geometry, cell, r, s, u, v, covariant, out, k):
    a = jacobian_column(geometry, cell, 0, 1, 2, s)
    b = jacobian_column(geometry, cell, 0, 2, 1, r)
    c = jacobian_column(geometry, cell, 1, 1, 2, s)
    d = jacobian_column(geometry, cell, 1, 2, 1, r)
    det = a * d - b * c
    if covariant:
        out[k, 0] = (d * u - c * v) / det
        out[k, 1] = (a * v - b * u) / det
    else:
        out[k, 0] = (a * u + b * v) / det
        out[k, 1] = (c * u + d * v) / det


@tack.kernel
def probes(modal, geometry, points, ids, covariant, out):
    for k in range(ids.shape[0]):
        cell = ids[k]
        r = points[k, 0]
        s = points[k, 1]
        u = tack.f64(0.0)
        v = tack.f64(0.0)
        for i in range(3):
            for j in range(3):
                p = legendre(i, r) * legendre(j, s)
                u += modal[cell, 3 * i + j] * p
                v += modal[cell, 9 + 3 * i + j] * p
        physical(geometry, cell, r, s, u, v, covariant, out, k)


@tack.kernel
def fixed(oriented, tabulation, geometry, points, ids, covariant, out):
    for k in range(ids.shape[0]):
        cell = ids[k]
        q = k % tabulation.shape[0]
        u = tack.f64(0.0)
        v = tack.f64(0.0)
        for i in range(oriented.shape[1]):
            u += oriented[cell, i] * tabulation[q, i, 0]
            v += oriented[cell, i] * tabulation[q, i, 1]
        physical(geometry, cell, points[q, 0], points[q, 1], u, v, covariant, out, k)


def make_mesh():
    xy = np.array([[0, 0], [1, 0.1], [2.1, 0], [-0.1, 1], [1.2, 1.3], [2, 1.1]])
    # Second cell rotated 180 degrees. The shared reference edges run oppositely.
    cells = np.array([[0, 1, 3, 4], [5, 4, 2, 1]], dtype=np.int64)
    coordinate = basix.ufl.element('P', 'quadrilateral', 1, shape=(2,))
    return mesh.create_mesh(MPI.COMM_SELF, cells, coordinate, xy)


def orientation_table(domain, element):
    # Writer side: translate the producer's edge bits into opaque lookup indices.
    domain.topology.create_entity_permutations()
    permutations = domain.topology.get_cell_permutation_info()
    unique, codes = np.unique(permutations, return_inverse=True)
    tables = []
    for bits in unique:
        transform = np.eye(element.dim)
        for edge, matrix in enumerate(element.base_transformations()):
            if int(bits) & (1 << edge):
                transform = matrix @ transform
        tables.append(transform.T)  # transform coefficients, dual to basis functions
    assert len(unique) == 2
    return codes.astype(np.int32), np.array(tables)


def run(domain, family):
    rng = np.random.default_rng(129)
    e = basix.create_element(family, basix.CellType.quadrilateral, 2, basix.LagrangeVariant.legendre)
    space = fem.functionspace(domain, basix.ufl.wrap_element(e))
    field = fem.Function(space)
    field.x.array[:] = rng.normal(size=field.x.array.size)
    connectivity = np.stack([space.dofmap.cell_dofs(c) for c in range(2)])
    codes, transforms = orientation_table(domain, e)
    geometry = domain.geometry.x[domain.geometry.dofmaps[0], :2]
    basis = e.coefficient_matrix
    assert basis.shape == (12, 18)
    covariant = e.map_type == basix.MapType.covariantPiola
    def array(x):
        return tack.array(np.ascontiguousarray(x))

    oriented = tack.empty(connectivity.shape, dtype=tack.f64)
    modal = tack.empty((2, 18), dtype=tack.f64)
    orient(array(field.x.array), array(connectivity), array(codes), array(transforms), oriented)
    contract(oriented, array(basis), modal)
    geom = array(geometry)
    for shared in (False, True):
        count = 1024
        ids = np.repeat(np.arange(2, dtype=np.int32), count)
        q = rng.uniform(0.01, 0.99, (count if shared else len(ids), 2))
        points = np.tile(q, (2, 1)) if shared else q
        xyz = np.zeros((len(ids), 3))
        for cell in range(2):
            rows = ids == cell
            xyz[rows] = domain.geometry.cmaps[0].push_forward(
                points[rows], domain.geometry.x[domain.geometry.dofmaps[0][cell]])
        reference = field.eval(xyz, ids)
        out = tack.empty((len(ids), 2), dtype=tack.f64)
        if shared:
            polys = basix.polynomials.tabulate_polynomial_set(
                e.cell_type, basix.PolysetType.standard, 2, 0, q)[0]
            table = np.einsum('ivm,mq->qiv', basis.reshape(e.dim, 2, 9), polys)
            kernel, args = fixed, (oriented, array(table), geom, array(q), array(ids), covariant, out)
        else:
            kernel, args = probes, (modal, geom, array(q), array(ids), covariant, out)
        kernel(*args)
        error = np.max(np.abs(out.numpy() - reference))
        assert error < 1e-11, error
        # Independent Basix basis tabulation and map at the original coordinates.
        # DOLFINx.eval also has to invert the bilinear geometry from physical points.
        phi = e.tabulate(0, points)[0]
        weights = oriented.numpy()[ids]
        ref_values = np.einsum('qiv,qi->qv', phi, weights)
        corners = geometry[ids]
        twist = corners[:, 3] - corners[:, 2] - corners[:, 1] + corners[:, 0]
        dx = corners[:, 1] - corners[:, 0] + points[:, 1:2] * twist
        dy = corners[:, 2] - corners[:, 0] + points[:, 0:1] * twist
        jac = np.stack((dx, dy), axis=2)
        def push(values):
            return e.push_forward(values[:, None, :], jac, np.linalg.det(jac),
                                  np.linalg.inv(jac))[:, 0]
        basix_error = np.max(np.abs(out.numpy() - push(ref_values)))
        assert basix_error < 1e-12, basix_error
        raw_values = np.einsum('qiv,qi->qv', phi, field.x.array[connectivity[ids]])
        assert np.max(np.abs(push(raw_values) - reference)) > 1e-2
        times = []
        for _ in range(11):
            start = perf_counter()
            kernel(*args)
            tack.sync()
            times.append(perf_counter() - start)
        print(f'{family.name} {"fixed" if shared else "probes"}: DOLFINx {error:.3g}, Basix {basix_error:.3g}, '
              f'median warm evaluation {np.median(times)*1e3:.3f} ms for {len(ids)} points')


if __name__ == '__main__':
    tack.set_default_device('cpu')
    domain = make_mesh()
    for family in (basix.ElementFamily.RT, basix.ElementFamily.N1E):
        run(domain, family)
