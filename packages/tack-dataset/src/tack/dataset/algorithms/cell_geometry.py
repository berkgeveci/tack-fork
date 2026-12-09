# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``cell_geometry``: a ``CellGeometry(measure, centroid)`` of each cell: fields on cells. A 3D cell's volume, by the divergence theorem over its faces -- polyhedral or of a shape -- with faces taken as fans from their points' means, so a cell with non-planar faces is measured as that polyhedron (a hexahedron with warped faces is not quite its trilinear volume); its faces must be wound out of it. A quad's area, its bilinear patch's by Gauss quadrature; any other 2D cell's, the fan of triangles from its points' mean (each signed by the cell's Newell normal)."""

from typing import NamedTuple

import tack
from tack.dataset import shapes
from tack.dataset.algorithms._common import _measure_unit, _table, _vectors
from tack.dataset.dataset import Field
from tack.dataset.spaces import H1, L2, Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['CellGeometry', 'cell_geometry']


@tack.func
def _divergence_geometry(cells, c):
    """Cell ``c``'s volume and centroid by the divergence theorem over its faces,
    each walked outward and fanned from its points' mean, taken from the cell's
    first point so cells far from the origin keep their precision."""
    origin = cells.side_position(c, 0, 0)
    six = 0.0
    weighted = tack.vec3(0.0, 0.0, 0.0)
    apexes = tack.vec3(0.0, 0.0, 0.0)
    for k in range(cells.num_faces(c)):
        size = cells.side_num_points(c, k)
        apex = tack.vec3(0.0, 0.0, 0.0)
        for j in range(size):
            apex += cells.side_position(c, k, j) - origin
        apex = apex / size
        apexes += apex
        for j in range(size):
            a = cells.side_position(c, k, j) - origin
            b = cells.side_position(c, k, j + 1 if j + 1 < size else 0) - origin
            t = a.dot(b.cross(apex))
            six += t
            weighted += t * (a + b + apex)
    centroid = origin + apexes / cells.num_faces(c)
    if six != 0.0:
        centroid = origin + weighted / (4.0 * six)
    # (With no volume to weight by: the mean of its faces' centers of points.)
    return six / 6.0, centroid


@tack.kernel
def _cell_geometry(cells, volumes, centroids):
    for c in cells:
        volume, centroid = _divergence_geometry(cells, c)
        volumes[cells.entity_id(c)] = volume
        centroids[cells.entity_id(c)] = centroid


@tack.func
def axis_box(cells, c):
    """Whether hexahedron ``c`` is a box along the axes: its corners' coordinates
    equal, exactly, along each axis where a box's are (VTK's corner order) -- what a
    cell of an image, a rectilinear grid or a box set is, wherever it is held."""
    p0 = cells.corner_position(c, 0)
    p1 = cells.corner_position(c, 1)
    p2 = cells.corner_position(c, 2)
    p3 = cells.corner_position(c, 3)
    p4 = cells.corner_position(c, 4)
    p5 = cells.corner_position(c, 5)
    p6 = cells.corner_position(c, 6)
    p7 = cells.corner_position(c, 7)
    return (p0[0] == p3[0] and p0[0] == p4[0] and p0[0] == p7[0]
            and p1[0] == p2[0] and p1[0] == p5[0] and p1[0] == p6[0]
            and p0[1] == p1[1] and p0[1] == p4[1] and p0[1] == p5[1]
            and p3[1] == p2[1] and p3[1] == p6[1] and p3[1] == p7[1]
            and p0[2] == p1[2] and p0[2] == p2[2] and p0[2] == p3[2]
            and p4[2] == p5[2] and p4[2] == p6[2] and p4[2] == p7[2])


@tack.func
def _signed_twice_area(a, b, unit):
    """Twice the area of the triangle on ``a`` and ``b`` (from a polygon's fan
    center), negative where it winds against ``unit``, the polygon's normal."""
    cross = a.cross(b)
    twice = cross.norm()
    return twice if cross.dot(unit) >= 0.0 else -twice


@tack.kernel
def _polygon_geometry(cells, areas, centroids):
    for c in cells:
        # The fan of triangles from its points' mean, as Tack interpolates and
        # locates in a polygon: each triangle's own area, signed by the polygon's
        # normal (Newell's, over its edges walked its way), so a non-planar polygon
        # measures as that fan, not its projection onto the normal.
        origin = cells.side_position(c, 0, 0)
        n = tack.vec3(0.0, 0.0, 0.0)
        for k in range(cells.num_faces(c)):
            n += (cells.side_position(c, k, 0) - origin).cross(
                cells.side_position(c, k, 1) - origin)
        length = n.norm()
        unit = n / length if length > 0.0 else n
        xc = tack.vec3(0.0, 0.0, 0.0)          # its points' mean: each edge's first
        for k in range(cells.num_faces(c)):
            xc += cells.side_position(c, k, 0) - origin
        xc = xc / cells.num_faces(c)
        twice = 0.0
        weighted = tack.vec3(0.0, 0.0, 0.0)
        for k in range(cells.num_faces(c)):
            a = cells.side_position(c, k, 0) - origin - xc
            b = cells.side_position(c, k, 1) - origin - xc
            t = _signed_twice_area(a, b, unit)
            twice += t
            weighted += t * (a + b)
        areas[cells.entity_id(c)] = 0.5 * twice
        if twice != 0.0:
            centroids[cells.entity_id(c)] = origin + xc + weighted / (3.0 * twice)
        else:
            # No area to weight by: the mean of its points.
            centroids[cells.entity_id(c)] = origin + xc


#: A 2D shape's corners in order round it.
_ROUND = {shapes.Triangle: (0, 1, 2), shapes.Quad: (0, 1, 2, 3), shapes.Pixel: (0, 1, 3, 2)}


@tack.kernel
def _corner_polygon_geometry(cells, order, areas, centroids):
    # As _polygon_geometry, round the shape's corners: a triangle, quad or pixel
    # among cells of a higher dimension, whose views have no sides of it.
    for c in cells:
        size = order.shape[0]
        origin = cells.corner_position(c, order[0])
        n = tack.vec3(0.0, 0.0, 0.0)
        for k in range(size):
            n += (cells.corner_position(c, order[k]) - origin).cross(
                cells.corner_position(c, order[k + 1 if k + 1 < size else 0]) - origin)
        length = n.norm()
        unit = n / length if length > 0.0 else n
        xc = tack.vec3(0.0, 0.0, 0.0)
        for k in range(size):
            xc += cells.corner_position(c, order[k]) - origin
        xc = xc / size
        twice = 0.0
        weighted = tack.vec3(0.0, 0.0, 0.0)
        for k in range(size):
            a = cells.corner_position(c, order[k]) - origin - xc
            b = cells.corner_position(c, order[k + 1 if k + 1 < size else 0]) - origin - xc
            t = _signed_twice_area(a, b, unit)
            twice += t
            weighted += t * (a + b)
        areas[cells.entity_id(c)] = 0.5 * twice
        if twice != 0.0:
            centroids[cells.entity_id(c)] = origin + xc + weighted / (3.0 * twice)
        else:
            centroids[cells.entity_id(c)] = origin + xc


@tack.kernel
def _quad_geometry(cells, points, weights, areas, centroids):
    # A quad is its bilinear patch: the area element |Xu x Xv| summed at Gauss
    # points (a square root, exact in no rule, but within rounding of the patch's
    # area at four points an axis unless the quad is twisted far out of plane),
    # signed by the quad's Newell normal, so a planar quad that is not convex
    # measures its own area. Positions from its first corner.
    for c in cells:
        origin = cells.corner_position(c, 0)
        b = cells.corner_position(c, 1) - origin
        e = cells.corner_position(c, 2) - origin
        d = cells.corner_position(c, 3) - origin
        n = e.cross(d - b)
        length = n.norm()
        unit = n / length if length > 0.0 else n
        area = weights[0] * 0.0
        weighted = b * 0.0
        for q in range(weights.shape[0]):
            u = points[q][0]
            v = points[q][1]
            xu = (1.0 - v) * b + v * (e - d)
            xv = (1.0 - u) * d + u * (e - b)
            t = weights[q] * _signed_twice_area(xu, xv, unit)
            area += t
            weighted += t * (u * (1.0 - v) * b + u * v * e + (1.0 - u) * v * d)
        areas[cells.entity_id(c)] = area
        if area != 0.0:
            centroids[cells.entity_id(c)] = origin + weighted / area
        else:
            # No area to weight by: the mean of its corners.
            centroids[cells.entity_id(c)] = origin + 0.25 * (b + e + d)


@tack.kernel
def _line_geometry(cells, lengths, centroids):
    for c in cells:
        # Each segment's length, and its midpoint weighted by it, from the chain's
        # first point.
        origin = cells.point_position(cells.line_point_id(c, 0))
        total = 0.0
        weighted = origin - origin
        points = origin - origin
        for j in range(cells.line_num_points(c) - 1):
            a = cells.point_position(cells.line_point_id(c, j)) - origin
            b = cells.point_position(cells.line_point_id(c, j + 1)) - origin
            length = (b - a).norm()
            total += length
            weighted += length * (a + b)
            points += b
        lengths[cells.entity_id(c)] = total
        if total != 0.0:
            centroids[cells.entity_id(c)] = origin + weighted / (2.0 * total)
        else:
            # No length to weight by: the mean of its points.
            centroids[cells.entity_id(c)] = origin + points / cells.line_num_points(c)


@tack.kernel
def _corner_geometry(cells, lengths, centroids):
    # A line's length and midpoint; a vertex's point, measuring nothing.
    for c in cells:
        a = cells.corner_position(c, 0)
        b = cells.corner_position(c, cells.NUM_POINTS - 1)
        lengths[cells.entity_id(c)] = (b - a).norm()
        centroids[cells.entity_id(c)] = 0.5 * (a + b)


class CellGeometry(NamedTuple):
    """``cell_geometry``'s fields, on the cells."""

    measure: Field
    centroid: Field


@on_inputs_device
def cell_geometry(data, level=None):
    """``CellGeometry(measure, centroid)`` of each cell: fields on cells. A 3D cell's volume, by the
    divergence theorem over its faces -- polyhedral or of a shape -- with faces
    taken as fans from their points' means, so a cell with non-planar faces is
    measured as that polyhedron (a hexahedron with warped faces is not quite its
    trilinear volume); its faces must be wound out of it. A quad's area is its
    bilinear patch's, by 4 x 4 Gauss points (within rounding unless it is
    twisted far out of plane), as ``integrate`` integrates over it. A triangle's,
    pixel's or polygon's is the fan of triangles from its points' mean, Tack's
    model of a polygon, each triangle's own area. Both are signed by the cell's
    Newell normal, so a planar cell that is not convex measures its own area,
    and a non-planar one is not measured as its projection onto that normal
    (which measured a contour's wrinkled free surface 1% small; VTK measures a
    quad so). A line's or a polyline's length, and the
    centroid of its segments; a vertex's point, with measure 0.

    On a curved geometry (``H1`` above order 1, or an ``L2`` one of order 2 or
    more) each cell is measured as it is, by quadrature through its own map
    (``integrate.cell_measures``): its volume, area or length, and the centroid
    those weigh. (A curved cell was measured by its corners.)

    The fields are kept with the mesh (``mesh_kept``): computed once a mesh, and
    again when its geometry changes.

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one
    ``level``'s): every box at once, each box's own, bit for bit; a field result
    is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [], level)
    from tack.dataset.algorithms._common import mesh_kept

    return mesh_kept(data, "cell_geometry", lambda: _cell_geometry_of(data))


@tack.kernel
def _hexahedron_geometry(cells, volumes, centroids):
    # A box along the axes (``axis_box``) of some volume: its extent's product and
    # its middle (its corners 0 and 6), what the divergence theorem gives but for
    # rounding, at a small part of its cost; any other hexahedron by that theorem.
    for c in cells:
        e = cells.entity_id(c)
        low = cells.corner_position(c, 0)
        high = cells.corner_position(c, 6)
        extent = high - low
        volume = extent[0] * extent[1] * extent[2]
        if axis_box(cells, c) and volume != 0.0:
            volumes[e] = volume
            centroids[e] = (low + high) * 0.5
        else:
            v, centroid = _divergence_geometry(cells, c)
            volumes[e] = v
            centroids[e] = centroid


def _cell_geometry_of(data):
    space = data.geometry.space
    if getattr(data.topology, "reference_cells", True) and (
            (isinstance(space, H1) and space.order > 1)
            or (isinstance(space, L2) and space.tensor)):
        from tack.dataset.algorithms.integrate import cell_measures

        volumes, centroids = cell_measures(data)
        return CellGeometry(Field(Values(data, "cells"), volumes, _measure_unit(data)),
                            Field(Values(data, "cells"), centroids, data.unit))
    n = data.num_cells
    volumes = tack.empty((n,), data.dtype)
    centroids = _vectors(n, data.dtype)
    for group in data.launch_groups("cells", []):
        if group.count and group.shape is shapes.Hexahedron:
            # Boxes along the axes measured as boxes, wherever they are held
            # (AMR-Wind's box set: 3.0 s to 0.04).
            _hexahedron_geometry(data.domain_view("cells", group), volumes, centroids)
        elif group.count and group.shape.DIMENSION == 3:
            _cell_geometry(data.domain_view("cells", group), volumes, centroids)
        elif group.count and group.shape is shapes.Quad:
            from tack.dataset.algorithms.integrate import _QUAD_POINTS, _tables

            _quad_geometry(data.domain_view("cells", group),
                           *_tables(data, shapes.Quad, _QUAD_POINTS), volumes, centroids)
        elif group.count and group.shape.DIMENSION < data.topology.dimension and \
                group.shape in _ROUND:
            _corner_polygon_geometry(data.domain_view("cells", group),
                                     _table(("round", group.shape), _ROUND[group.shape]),
                                     volumes, centroids)
        elif group.count and group.shape.DIMENSION == 2:
            _polygon_geometry(data.domain_view("cells", group), volumes, centroids)
        elif group.count and group.shape is shapes.PolyLine:
            _line_geometry(data.domain_view("cells", group), volumes, centroids)
        elif group.count:
            _corner_geometry(data.domain_view("cells", group), volumes, centroids)
    return CellGeometry(Field(Values(data, "cells"), volumes, _measure_unit(data)),
                        Field(Values(data, "cells"), centroids, data.unit))
