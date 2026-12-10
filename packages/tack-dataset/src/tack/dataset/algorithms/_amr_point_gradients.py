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
from tack.dataset.algorithms.gradients import _HEXAHEDRON_NEXT, _HEXAHEDRON_SIGN, _edges_frame

__all__ = ["point_gradients"]

# A hexahedron's vertex v at offset (_VX[v], _VY[v], _VZ[v]) from its first corner.
_VX = tack.constant((0, 1, 1, 0, 0, 1, 1, 0), tack.i32)
_VY = tack.constant((0, 0, 1, 1, 0, 0, 1, 1), tack.i32)
_VZ = tack.constant((0, 0, 0, 0, 1, 1, 1, 1), tack.i32)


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
        ea = (xa - x) * sa
        eb = (xb - x) * sb
        ed = (xd - x) * sd
        pg = tack.vec3((va - v) * sa, (vb - v) * sb, (vd - v) * sd)
        bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
        return (pg[0] * bc + pg[1] * ca + pg[2] * ab) / det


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
        ea = (xa - x) * sa
        eb = (xb - x) * sb
        ed = (xd - x) * sd
        da = (va - v) * sa
        db = (vb - v) * sb
        dd = (vd - v) * sd
        bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
        g0 = (da[0] * bc + db[0] * ca + dd[0] * ab) / det
        g1 = (da[1] * bc + db[1] * ca + dd[1] * ab) / det
        g2 = (da[2] * bc + db[2] * ca + dd[2] * ab) / det
        return [g0[0], g0[1], g0[2], g1[0], g1[1], g1[2], g2[0], g2[1], g2[2]]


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


@tack.kernel
def _box_gradients(kind, grid, cells, global_of, values, halo, out):
    # Every point: its own box's cells.
    for p in grid:
        b = grid.grids[p[2] // grid.nz]
        k = p[2] % grid.nz
        out[grid.point_start[b] + p[0] + grid.nx * (p[1] + grid.ny * k)] = _point_gradient(
            kind, cells, values, halo, global_of[b], p[0], p[1], k, grid.cx, grid.cy,
            grid.cz, 0)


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
                _box_gradients(kind, points, tables.cells, tables.global_of, values, halo,
                               out)
                faces = _FacePoints(points)
                if faces.total:
                    _face_gradients(kind, faces, tables.cells, tables.global_of, values,
                                    halo, out)
    return out


def point_gradients(amr, data, values, level=None):
    """The gradients at the box set ``data``'s points (of the whole 3D hierarchy
    ``amr``) of its point ``values`` -- scalar, or vectors of ``k`` components (``3k``
    values a point, row by row) -- across box faces within each level (the module's
    docstring); with ``level``, that level's points alone, only its boxes' points
    computed (``level_grids``). Collective over the hierarchy's ranks (the halo's
    exchange)."""
    tables = face_tables(amr, data)
    values = arrays.materialize(values)
    width = arrays.width_of(values)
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
