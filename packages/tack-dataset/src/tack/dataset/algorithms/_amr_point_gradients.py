# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Gradients at the points of a 3D AMR hierarchy's point field, across box faces
within each level (``docs/design/plans/amr-box-sets.md``, D7), as projection to points
reads across them (``_amr_faces``).

At the points a gradient is each cell's gradient at the point, averaged over the
cells around it (``gradients(at="points")``, VTK's vtkGradientFilter's). Box by box,
a point on a face that boxes share averages only its own box's cells. Here the cells
around a point are found in its level: one in a sibling box (on this rank, or on
another through the halo of its points) gives its gradient at the point as the
sibling computes it, from the sibling's own point values and positions.

- **Inside a box**, a point's gradient is box by box's, bit for bit: the same
  corner gradients (``_hexahedron_corner``'s edges, ``_edges_frame``), summed in
  increasing cell id and divided by their number.
- **Where every cell around a point is in its level**, it is the gradient at the
  point of a ghost layer's grown box (``ghost_cells(amr, 1)``) where the ghost points
  hold the siblings' values, which a field the boxes agree on (one projected across
  faces) gives bit for bit.
- **At a coarse-fine face**, the mean of the level's own cells there.

As projection, in two passes: every point its own box's cells, then the points on
box faces across them (``_FacePoints``)."""

import tack
from tack import arrays
from tack.dataset.algorithms._amr_faces import _FacePoints, face_tables, halo_of, level_grids
from tack.dataset.algorithms.gradients import _HEXAHEDRON_NEXT, _HEXAHEDRON_SIGN, world_gradient

__all__ = ["point_gradients"]

# A hexahedron's vertex v at offset (_VX[v], _VY[v], _VZ[v]) from its first corner.
_VX = tack.constant((0, 1, 1, 0, 0, 1, 1, 0), tack.i32)
_VY = tack.constant((0, 0, 1, 1, 0, 0, 1, 1), tack.i32)
_VZ = tack.constant((0, 0, 0, 0, 1, 1, 1, 1), tack.i32)
# Corner c's three neighbours (_HEXAHEDRON_NEXT's, along x, y and z in turn) among a
# point's seven: itself (0), then along x, y and z, forward and back (1 to 6).
_SLOT = tack.constant((1, 3, 5, 2, 3, 5, 2, 4, 5, 1, 4, 5, 1, 3, 6, 2, 3, 6, 2, 4, 6, 1, 4, 6),
                      tack.i32)


@tack.func
def _corner(cells, values, halo, j, c0, c1, c2, v):
    """Box ``j``'s cell ``c`` (level indices): its vertex ``v``'s position and value."""
    q0 = c0 + _VX[v]
    q1 = c1 + _VY[v]
    q2 = c2 + _VZ[v]
    return cells.position(j, q0, q1, q2), cells.point_value(values, halo, j, q0, q1, q2)


@tack.device_class
class _Scalar:
    """A scalar field's gradient: a 3-vector."""

    @tack.func
    def zero(self):
        return tack.vec3(0.0, 0.0, 0.0)

    @tack.func
    def cell(self, cells, values, halo, j, c0, c1, c2, corner):
        """Cell ``c`` of box ``j``: its gradient at vertex ``corner``, as
        ``_corner_gradient_means`` computes it."""
        x, v = _corner(cells, values, halo, j, c0, c1, c2, corner)
        xa, va = _corner(cells, values, halo, j, c0, c1, c2, _HEXAHEDRON_NEXT[3 * corner])
        xb, vb = _corner(cells, values, halo, j, c0, c1, c2, _HEXAHEDRON_NEXT[3 * corner + 1])
        xd, vd = _corner(cells, values, halo, j, c0, c1, c2, _HEXAHEDRON_NEXT[3 * corner + 2])
        sa = tack.f32(_HEXAHEDRON_SIGN[3 * corner])
        sb = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 1])
        sd = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 2])
        # The edges lie along x, y and z (``_frame``).
        ax = (xa[0] - x[0]) * sa
        by = (xb[1] - x[1]) * sb
        dz = (xd[2] - x[2]) * sd
        bcx = by * dz
        det = ax * bcx
        return tack.vec3((va - v) * sa * bcx / det, (vb - v) * sb * (dz * ax) / det,
                         (vd - v) * sd * (ax * by) / det)


@tack.device_class
class _Rows:
    """A 3-vector field's gradient: ``d(u_i)/d(x_j)`` at ``3 i + j``."""

    @tack.func
    def zero(self):
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    @tack.func
    def cell(self, cells, values, halo, j, c0, c1, c2, corner):
        """Cell ``c`` of box ``j``: its gradient at vertex ``corner``, as
        ``_vector_edge_gradients`` computes it."""
        x, v = _corner(cells, values, halo, j, c0, c1, c2, corner)
        xa, va = _corner(cells, values, halo, j, c0, c1, c2, _HEXAHEDRON_NEXT[3 * corner])
        xb, vb = _corner(cells, values, halo, j, c0, c1, c2, _HEXAHEDRON_NEXT[3 * corner + 1])
        xd, vd = _corner(cells, values, halo, j, c0, c1, c2, _HEXAHEDRON_NEXT[3 * corner + 2])
        sa = tack.f32(_HEXAHEDRON_SIGN[3 * corner])
        sb = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 1])
        sd = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 2])
        # The edges lie along x, y and z (``_frame``).
        ax = (xa[0] - x[0]) * sa
        by = (xb[1] - x[1]) * sb
        dz = (xd[2] - x[2]) * sd
        bcx = by * dz
        cay = dz * ax
        abz = ax * by
        det = ax * bcx
        da = (va - v) * sa
        db = (vb - v) * sb
        dd = (vd - v) * sd
        return [da[0] * bcx / det, db[0] * cay / det, dd[0] * abz / det,
                da[1] * bcx / det, db[1] * cay / det, dd[1] * abz / det,
                da[2] * bcx / det, db[2] * cay / det, dd[2] * abz / det]


@tack.func
def _point_gradient(kind, cells, values, halo, g, p0, p1, p2, cx, cy, cz, across):
    """Box ``g``'s point ``p`` (box indices; ``c`` its cells along each axis): the mean
    of the gradients at it of the cells around it, in increasing (k, j, i), its own
    box's, and with ``across`` its level's other boxes' too (the last found first)."""
    level = cells.table.level[g]
    total = kind.zero()
    n = 0
    last = tack.i64(-1)
    for dk in range(2):
        for dj in range(2):
            for di in range(2):
                ci = p0 - 1 + di
                cj = p1 - 1 + dj
                ck = p2 - 1 + dk
                corner = 4 * (1 - dk) + 2 * (1 - dj) + ((1 - di) ^ (1 - dj))
                q0 = cells.table.lo[3 * g] + ci
                q1 = cells.table.lo[3 * g + 1] + cj
                q2 = cells.table.lo[3 * g + 2] + ck
                j = tack.i64(-1)
                if ci >= 0 and ci < cx and cj >= 0 and cj < cy and ck >= 0 and ck < cz:
                    j = g
                elif across == 1:
                    if last >= 0 and cells.table.holds(last, q0, q1, q2, 0) == 1:
                        j = last
                    else:
                        j = cells.find(level, q0, q1, q2)
                    if j >= 0:
                        last = j
                        if cells.holds_cell(j, q0, q1, q2) == 0:
                            j = tack.i64(-1)
                if j >= 0:
                    gradient = kind.cell(cells, values, halo, j, q0, q1, q2, corner)
                    if n == 0:
                        total = gradient
                    else:
                        total += gradient
                    n += 1
    return total / n


@tack.func
def _seven(cells, g, q0, q1, q2):
    """Box ``g``'s point ``q`` (level indices) and its six neighbours along the axes:
    their positions' x, y and z, each a 7-vector in ``_SLOT``'s order, as the box's
    positions give them."""
    c = cells.position(g, q0, q1, q2)
    xp = cells.position(g, q0 + 1, q1, q2)
    xm = cells.position(g, q0 - 1, q1, q2)
    yp = cells.position(g, q0, q1 + 1, q2)
    ym = cells.position(g, q0, q1 - 1, q2)
    zp = cells.position(g, q0, q1, q2 + 1)
    zm = cells.position(g, q0, q1, q2 - 1)
    return ([c[0], xp[0], xm[0], yp[0], ym[0], zp[0], zm[0]],
            [c[1], xp[1], xm[1], yp[1], ym[1], zp[1], zm[1]],
            [c[2], xp[2], xm[2], yp[2], ym[2], zp[2], zm[2]])


@tack.func
def _seven_rows(cells, values, g, q0, q1, q2):
    """``_seven_values`` of a 3-vector field: each component a 7-vector."""
    c = cells.point_value(values, values, g, q0, q1, q2)
    xp = cells.point_value(values, values, g, q0 + 1, q1, q2)
    xm = cells.point_value(values, values, g, q0 - 1, q1, q2)
    yp = cells.point_value(values, values, g, q0, q1 + 1, q2)
    ym = cells.point_value(values, values, g, q0, q1 - 1, q2)
    zp = cells.point_value(values, values, g, q0, q1, q2 + 1)
    zm = cells.point_value(values, values, g, q0, q1, q2 - 1)
    return ([c[0], xp[0], xm[0], yp[0], ym[0], zp[0], zm[0]],
            [c[1], xp[1], xm[1], yp[1], ym[1], zp[1], zm[1]],
            [c[2], xp[2], xm[2], yp[2], ym[2], zp[2], zm[2]])


@tack.func
def _seven_values(cells, values, g, q0, q1, q2):
    """Box ``g``'s values at point ``q`` and its six neighbours, in ``_SLOT``'s order."""
    return [cells.point_value(values, values, g, q0, q1, q2),
            cells.point_value(values, values, g, q0 + 1, q1, q2),
            cells.point_value(values, values, g, q0 - 1, q1, q2),
            cells.point_value(values, values, g, q0, q1 + 1, q2),
            cells.point_value(values, values, g, q0, q1 - 1, q2),
            cells.point_value(values, values, g, q0, q1, q2 + 1),
            cells.point_value(values, values, g, q0, q1, q2 - 1)]


@tack.func
def _frame(px, py, pz, corner):
    """Corner ``corner``'s frame (``_edges_frame``'s) on an axis-aligned box, from a
    point's seven positions: its edges (``_hexahedron_corner``'s) lie along x, y and
    z in turn, so of the cross products ``eb x ed``, ``ed x ea`` and ``ea x eb`` only
    the x, y and z components are not zero, and the determinant is ``ea``'s x times
    the first. The same products as the general frame's, whose other terms are
    zeros; so the same gradient, but for the sign of a zero."""
    sa = tack.f32(_HEXAHEDRON_SIGN[3 * corner])
    sb = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 1])
    sd = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 2])
    ax = (px[_SLOT[3 * corner]] - px[0]) * sa
    by = (py[_SLOT[3 * corner + 1]] - py[0]) * sb
    dz = (pz[_SLOT[3 * corner + 2]] - pz[0]) * sd
    bcx = by * dz
    return bcx, dz * ax, ax * by, ax * bcx


@tack.kernel
def _interior_scalar_gradients(grid, cells, global_of, values, out):
    # The points inside boxes (every cell around them their box's): the mean of the
    # eight cells' gradients at the point, from the point's seven values and
    # positions read once, the same arithmetic as _Scalar.cell, so the same bits.
    for p in grid:
        b = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        if (p[0] > 0 and p[0] < grid.nx - 1 and p[1] > 0 and p[1] < grid.ny - 1 and k > 0
                and k < grid.nz - 1):
            g = global_of[b]
            q0 = cells.table.lo[3 * g] + p[0]
            q1 = cells.table.lo[3 * g + 1] + p[1]
            q2 = cells.table.lo[3 * g + 2] + k
            px, py, pz = _seven(cells, g, q0, q1, q2)
            u = _seven_values(cells, values, g, q0, q1, q2)
            total = tack.vec3(0.0, 0.0, 0.0)
            for dk in range(2):
                for dj in range(2):
                    for di in range(2):
                        corner = 4 * (1 - dk) + 2 * (1 - dj) + ((1 - di) ^ (1 - dj))
                        bcx, cay, abz, det = _frame(px, py, pz, corner)
                        sa = tack.f32(_HEXAHEDRON_SIGN[3 * corner])
                        sb = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 1])
                        sd = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 2])
                        gradient = tack.vec3(
                            (u[_SLOT[3 * corner]] - u[0]) * sa * bcx / det,
                            (u[_SLOT[3 * corner + 1]] - u[0]) * sb * cay / det,
                            (u[_SLOT[3 * corner + 2]] - u[0]) * sd * abz / det)
                        if dk == 0 and dj == 0 and di == 0:
                            total = gradient
                        else:
                            total += gradient
            out[grid.point_start[b] + p[0] + grid.nx * (p[1] + grid.ny * k)] = total / 8


@tack.kernel
def _interior_row_gradients(grid, cells, global_of, values, out):
    # As _interior_scalar_gradients, for a 3-vector field (_Rows.cell's arithmetic).
    for p in grid:
        b = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        if (p[0] > 0 and p[0] < grid.nx - 1 and p[1] > 0 and p[1] < grid.ny - 1 and k > 0
                and k < grid.nz - 1):
            g = global_of[b]
            q0 = cells.table.lo[3 * g] + p[0]
            q1 = cells.table.lo[3 * g + 1] + p[1]
            q2 = cells.table.lo[3 * g + 2] + k
            px, py, pz = _seven(cells, g, q0, q1, q2)
            ux, uy, uz = _seven_rows(cells, values, g, q0, q1, q2)
            total = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            for dk in range(2):
                for dj in range(2):
                    for di in range(2):
                        corner = 4 * (1 - dk) + 2 * (1 - dj) + ((1 - di) ^ (1 - dj))
                        bcx, cay, abz, det = _frame(px, py, pz, corner)
                        sa = tack.f32(_HEXAHEDRON_SIGN[3 * corner])
                        sb = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 1])
                        sd = tack.f32(_HEXAHEDRON_SIGN[3 * corner + 2])
                        a = _SLOT[3 * corner]
                        bb = _SLOT[3 * corner + 1]
                        d = _SLOT[3 * corner + 2]
                        da = tack.vec3((ux[a] - ux[0]) * sa, (uy[a] - uy[0]) * sa,
                                       (uz[a] - uz[0]) * sa)
                        db = tack.vec3((ux[bb] - ux[0]) * sb, (uy[bb] - uy[0]) * sb,
                                       (uz[bb] - uz[0]) * sb)
                        dd = tack.vec3((ux[d] - ux[0]) * sd, (uy[d] - uy[0]) * sd,
                                       (uz[d] - uz[0]) * sd)
                        gradient = [da[0] * bcx / det, db[0] * cay / det, dd[0] * abz / det,
                                    da[1] * bcx / det, db[1] * cay / det, dd[1] * abz / det,
                                    da[2] * bcx / det, db[2] * cay / det, dd[2] * abz / det]
                        if dk == 0 and dj == 0 and di == 0:
                            total = gradient
                        else:
                            total += gradient
            out[grid.point_start[b] + p[0] + grid.nx * (p[1] + grid.ny * k)] = total / 8


@tack.kernel
def _face_gradients(kind, faces, cells, global_of, values, halo, out):
    # The points on box faces: the cells of their level around them.
    for s in range(faces.total):
        q, pi, pj, k = faces.point(s)
        b = faces.grid.grids[q]
        out[faces.grid.point_start[b] + pi + faces.grid.nx * (pj + faces.grid.ny * k)] = \
            _point_gradient(kind, cells, values, halo, global_of[b], pi, pj, k,
                            faces.grid.cx, faces.grid.cy, faces.grid.cz, 1)


@tack.kernel
def _component(values, k, out):
    for i in range(out.shape[0]):
        out[i] = values[i][k]


@tack.kernel
def _place(rows, k, out):
    for i in range(out.shape[0]):
        g = rows[i]
        out[i][3 * k] = g[0]
        out[i][3 * k + 1] = g[1]
        out[i][3 * k + 2] = g[2]


def _of(amr, data, tables, kind, values, width, level):
    from tack.dataset.algorithms.project import _GridPoints

    halo, _ = halo_of(amr, tables, data, values, "points")
    with data.device:
        grids, count = level_grids(data, level)
        out = tack.empty((count,), tack.vec(width, data.dtype))
        if count:
            for grid in grids:
                points = _GridPoints(*grid)
                interior = (_interior_row_gradients if width == 9
                            else _interior_scalar_gradients)
                interior(points, tables.cells, tables.global_of, values, out)
                faces = _FacePoints(points)
                if faces.total:
                    _face_gradients(kind, faces, tables.cells, tables.global_of, values,
                                    halo, out)
    return out


# -- 2D: quads' corner gradients as the general path takes them, averaged across faces --


@tack.kernel
def _quad_corners(cells, u, out):
    # Each quad's gradient at each of its corners, by cell id: world_gradient at the
    # corner, as the general path's _corner_gradients takes a 2D cell's.
    for c in cells:
        g0 = world_gradient(cells, u, c, cells.parametric_point(0))
        g1 = world_gradient(cells, u, c, cells.parametric_point(1))
        g2 = world_gradient(cells, u, c, cells.parametric_point(2))
        g3 = world_gradient(cells, u, c, cells.parametric_point(3))
        out[cells.entity_id(c)] = [g0[0], g0[1], g0[2], g1[0], g1[1], g1[2], g2[0], g2[1],
                                   g2[2], g3[0], g3[1], g3[2]]


@tack.func
def _corner_of(v, corner):
    # Corner ``corner``'s gradient of a cell's four (``_quad_corners``' row).
    return tack.vec3(v[3 * corner], v[3 * corner + 1], v[3 * corner + 2])


@tack.kernel
def _quad_point_means(grid, cells, global_of, corners, halo, out, across):
    # Each point of a group of 2D boxes: the mean of the gradients at it of the cells
    # around it, in increasing (j, i) as the point links list them, its own box's
    # and with ``across`` its level's other boxes' (on another rank, the halo's).
    for p in grid:
        b = grid.grids[p[2] // grid.nz]
        g = global_of[b]
        level = cells.table.level[g]
        total = tack.vec3(0.0, 0.0, 0.0)
        n = 0
        last = tack.i64(-1)
        for dj in range(2):
            for di in range(2):
                ci = p[0] - 1 + di
                cj = p[1] - 1 + dj
                corner = 2 * (1 - dj) + ((1 - di) ^ (1 - dj))
                found = 0
                v = corners[0]
                if ci >= 0 and ci < grid.cx and cj >= 0 and cj < grid.cy:
                    v = corners[grid.cell_start[b] + ci + grid.cx * cj]
                    found = 1
                elif across == 1:
                    q0 = cells.table.lo[3 * g] + ci
                    q1 = cells.table.lo[3 * g + 1] + cj
                    q2 = cells.table.lo[3 * g + 2]
                    j = tack.i64(-1)
                    if last >= 0 and cells.table.holds(last, q0, q1, q2, 0) == 1:
                        j = last
                    else:
                        j = cells.find(level, q0, q1, q2)
                    if j >= 0:
                        last = j
                        lo0 = cells.table.lo[3 * j]
                        lo1 = cells.table.lo[3 * j + 1]
                        if cells.local[j] >= 0:
                            nx = cells.table.hi[3 * j] - lo0
                            v = corners[cells.cell_start[j] + (q0 - lo0) + nx * (q1 - lo1)]
                            found = 1
                        elif cells.holds_cell(j, q0, q1, q2) == 1:
                            w0 = cells.win_lo[3 * j]
                            w1 = cells.win_lo[3 * j + 1]
                            wx = cells.win_hi[3 * j] - w0
                            v = halo[cells.halo_start[j] + (q0 - w0) + wx * (q1 - w1)]
                            found = 1
                if found == 1:
                    gradient = _corner_of(v, corner)
                    if n == 0:
                        total = gradient
                    else:
                        total += gradient
                    n += 1
        out[grid.point_start[b] + p[0] + grid.nx * p[1]] = total / n


def _of_2d(amr, data, tables, values, level):
    """A 2D hierarchy's scalar point ``values``' gradients at the points, across box
    faces: every quad's corner gradients as the general path takes them, then each
    point's mean of the cells around it in its level."""
    from tack.dataset.algorithms.project import _GridPoints
    from tack.dataset.dataset import Field
    from tack.dataset.spaces import H1

    field = Field(H1(data), values)
    with data.device:
        corners = tack.empty((max(data.num_cells, 1),), tack.vec(12, data.dtype))
        for group in data.launch_groups("cells", [field]):
            if group.count:
                _quad_corners(data.domain_view("cells", group), field.view(group), corners)
    halo, _ = halo_of(amr, tables, data, corners, "cells")
    with data.device:
        grids, count = level_grids(data, level)
        out = tack.empty((count,), tack.vec3(data.dtype))
        if count:
            for grid in grids:
                _quad_point_means(_GridPoints(*grid), tables.cells, tables.global_of, corners,
                                  halo, out, 1)
    return out


def point_gradients(amr, data, values, level=None):
    """The gradients at the box set ``data``'s points (of the whole hierarchy
    ``amr``) of its point ``values`` -- scalar, or vectors of ``k`` components (``3k``
    values a point, row by row) -- across box faces within each level (the module's
    docstring); with ``level``, that level's points alone, only its boxes' points
    computed (``level_grids``). Collective over the hierarchy's ranks (the halo's
    exchange)."""
    tables = face_tables(amr, data)
    values = arrays.materialize(values)
    width = arrays.width_of(values)
    if amr.dimension == 2:
        # Quads: a component at a time, as the general path takes a 2D cell's.
        if not width:
            return _of_2d(amr, data, tables, values, level)
        with data.device:
            count = level_grids(data, level)[1]
            out = tack.empty((count,), tack.vec(3 * width, data.dtype))
            for k in range(width):
                part = tack.empty((arrays.size_of(values),), arrays.dtype_of(values))
                if part.shape[0]:
                    _component(values, k, part)
                rows = _of_2d(amr, data, tables, part, level)
                if count:
                    _place(rows, k, out)
        return out
    if not width:
        return _of(amr, data, tables, _Scalar(), values, 3, level)
    if width == 3:
        return _of(amr, data, tables, _Rows(), values, 9, level)
    with data.device:
        count = level_grids(data, level)[1]
        out = tack.empty((count,), tack.vec(3 * width, data.dtype))
        for k in range(width):
            part = tack.empty((arrays.size_of(values),), arrays.dtype_of(values))
            if part.shape[0]:
                _component(values, k, part)
            rows = _of(amr, data, tables, _Scalar(), part, 3, level)
            if count:
                _place(rows, k, out)
    return out
