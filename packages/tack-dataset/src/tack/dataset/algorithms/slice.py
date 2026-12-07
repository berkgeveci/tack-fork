# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``slice``: where ``function`` (``tack.dataset.implicit``) is zero: a contour of its values on the geometry, carrying fields as ``contour`` does. ``slice_plane`` is this with a ``Plane``."""

from tack.dataset.algorithms._common import _length
from tack.dataset.algorithms.contour import contour
from tack.dataset.algorithms.implicit_values import implicit_values
from tack.dataset.algorithms.project import project
from tack.dataset.implicit import Plane
from tack.dataset.spaces import H1
from tack.runtime.dispatch import on_inputs_device

__all__ = ['slice', 'slice_plane']


@on_inputs_device
def slice(data, function, merge_points=True, fields=None, value=0.0, subdivision=None,
          tolerance=None, exact=True):
    """Where ``function`` (``tack.dataset.implicit``) is ``value`` (zero by default):
    a contour of its values on the geometry, carrying fields as ``contour``
    does (``merge_points`` and ``fields`` are ``contour``'s). ``value`` may be
    a sequence, as ``contour``'s: every level in one
    pass, each output cell's in ``contour_value``. ``slice_plane`` is this
    with a ``Plane``. On a curved geometry (``H1`` above order 1) of segments,
    quads, pixels, hexahedra or voxels the cells are cut on linear sub-cells,
    as ``contour`` cuts them (``subdivision``, ``tolerance``, ``exact``); on
    other cells, linearized at their corners.

    A ``Plane`` through an image or a rectilinear grid of solid cells is cut by
    flying edges over the stretch of each row near the plane, its distance
    computed where it is read, as VTK's ``vtkFlyingEdgesPlaneCutter``: only the
    cells near the plane are visited, and nothing is stored for the others. A
    curvilinear grid's rows are all visited, its points lying anywhere, the
    distance still computed where read. Hidden and refined cells are left out in
    place. The triangles, points and values are the general path's, up to their
    order. (``exact`` does not keep a plane from the cutter: it matters only when
    cells are subdivided, and the cutter's cells are linear.)"""
    from tack.dataset.algorithms import _flying_edges

    if type(data.topology).__name__ == "BoxSetTopology":
        # A box set (study): each group of same-shaped boxes stacked into one
        # structured grid, so the plane cutter runs on it, the results appended.
        from tack.dataset.box_set import by_groups, plane_boxes
        from tack.dataset.implicit import Plane

        # Only the boxes a plane can cut are stacked: most of a hierarchy's are far.
        keep = plane_boxes(data, function, value) if type(function) is Plane else None
        return by_groups(slice, data, function, merge_points=merge_points, fields=fields,
                         value=value, subdivision=subdivision, tolerance=tolerance,
                         exact=exact, keep=keep)
    if (merge_points and subdivision is None and tolerance is None
            and _flying_edges.cuts(data, function)):
        from tack.dataset.algorithms.contour import plane_cut

        return plane_cut(data, function, value, fields)
    values = implicit_values(data, function)
    from tack.dataset.algorithms.subdivide import subdivides

    if (isinstance(values.space, H1) and values.space.order != 1
            and not subdivides(data, values)):
        # The function's values at the points: projected into order-1 H1, a
        # continuous field keeps them. contour refuses order 2, so slicing a
        # curved dataset raised.
        values = project(data, values, H1(data))
    return contour(data, values, value, merge_points=merge_points, fields=fields,
                   subdivision=subdivision, tolerance=tolerance, exact=exact)


@on_inputs_device
def slice_plane(data, origin, normal, merge_points=True, fields=None, value=0.0,
                subdivision=None, tolerance=None, exact=True):
    """The cut of the 3D cells by the plane through ``origin`` with ``normal`` (any
    length), as triangles: ``contour`` at zero of each position's signed distance
    to the plane along ``normal``. The distance is computed in the geometry's own
    space -- per point, or per cell corner for an ``L2`` geometry -- so the cut is
    the cells' own. ``value``, a signed distance along the unit normal, or a
    sequence of them, gives parallel planes, all in one pass. ``slice`` with a
    ``Plane``; ``merge_points``, ``fields``, ``subdivision``, ``tolerance`` (a
    distance) and ``exact`` are ``contour``'s."""
    origin = _length(data, origin, "slice_plane's origin")
    value = _length(data, value, "slice_plane's distance")
    if tolerance is not None:
        tolerance = _length(data, tolerance, "slice_plane's tolerance")
    return slice(data, Plane(origin, normal), merge_points=merge_points, fields=fields,
                 value=value, subdivision=subdivision, tolerance=tolerance, exact=exact)
