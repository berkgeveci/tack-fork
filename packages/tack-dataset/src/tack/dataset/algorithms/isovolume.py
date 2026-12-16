# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``isovolume``: the part of ``data`` where ``by`` -- point data (a field or its name) or an implicit function (``tack.dataset.implicit``) -- lies between ``lower`` and ``upper``: ParaView's Iso Volume, as a clip at each end of the range; a high-order field cut through subdivision, its crossings at the field's roots at both ends."""

import numpy as np

import tack
from tack import arrays
from tack.dataset.algorithms._common import _field, _in_unit_of
from tack.dataset.algorithms._refine import _masks
from tack.dataset.algorithms.clip import clip
from tack.dataset.algorithms.implicit_values import implicit_values
from tack.dataset.carry import selected
from tack.dataset.dataset import DataSet, Field
from tack.dataset.spaces import H1, Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['isovolume']

#: The name the range's field takes in a dataset that does not hold it (an
#: implicit function's values, or a field given as a ``Field`` of another name).
_RANGE = "__tack_isovolume__"

#: False clips twice on structured grids too (a test compares the two).
_ONE_PASS = True


@on_inputs_device
def isovolume(data, by, lower, upper, fields=None, subdivision=None, tolerance=None,
              exact=True, level=None, level_field=False):
    """Keeps the part of a dataset where a field or implicit function lies in a range.

    It is ParaView's Iso Volume: ``clip`` at ``lower`` and then, of what that
    keeps, ``clip`` below ``upper`` (``inside``), so cells wholly in the range
    keep their shape, cut cells become the pieces the clip tables list at both
    ends, and point data is interpolated onto the new points, cell data goes
    to each piece. A point at either end is kept. Polyhedra are clipped into
    polyhedra, as ``clip`` does.

    A curved geometry or a field above order 1 (or ``subdivision`` above 1, or
    a ``tolerance``) is cut through subdivision, as ``clip`` cuts it: the
    cells the field's Bernstein bound keeps entirely within the range stay as
    they are (curved, their fields of any order), and the others that the
    bound does not drop are cut in ``subdivision`` lattice steps. The second
    end's crossings are found along the sub-edges the first clip left, between
    a lattice point and the other or the first end's crossing.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    by : Field or str or tuple or implicit function
        Point data (a field or its key), or an implicit function
        (``tack.dataset.implicit``).
    lower : float
        The range's lower end.
    upper : float
        The range's upper end, above ``lower``: a range of no width would
        keep flat cells along the surface where ``by`` takes that value,
        which ``contour`` gives.
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.
    subdivision : int, optional
        The lattice steps a cell is cut into along each axis; by default the
        largest order of the field and the geometry.
    tolerance : float or quantity, optional
        In the field's unit: the fewest steps whose estimated error is within
        it, in place of ``subdivision``.
    exact : bool, optional
        Whether each crossing on a sub-cell's edge is where the field takes
        the end's value along it, at both ends, the fields evaluated there
        (default true), or where the line between the lattice values does.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.
    level_field : bool, optional
        Of an ``AMRDataSet``, whether to give each output cell its level, a
        cell field ``level`` (default false).

    Returns
    -------
    DataSet or PartitionedDataSet
        The part in the range. Through subdivision,
        ``PartitionedDataSet([whole, part])``: the cells kept whole and the cut
        of the others. Of an ``AMRDataSet``, one dataset whose cells are the
        boxes' outputs' cells; over MPI ranks a ``PartitionedDataSet``, one
        dataset a rank.

    Raises
    ------
    ValueError
        If ``lower`` is not below ``upper``, ``level`` or ``level_field`` is
        given for a dataset that is not an ``AMRDataSet``, or
        ``subdivision`` and ``tolerance`` are both given.
    TypeError
        If ``by`` is not a scalar field.
    NotImplementedError
        If the cells are polygons or polylines.

    Notes
    -----
    A crossing on an edge to a clip's centroid point (an average of
    crossings, which a hexahedron's, wedge's or pyramid's case may add) is on
    the straight line, as a single clip's centroid is.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        import functools

        from tack.dataset.algorithms.contour import _of_hierarchy

        run = functools.partial(isovolume, subdivision=subdivision, tolerance=tolerance,
                                exact=exact)
        return _of_hierarchy(run, data, by if isinstance(by, str) else None,
                             (by, lower, upper), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    from tack.dataset.algorithms.subdivide import split_by_range, subdivides
    from tack.dataset.ghosts import visible
    from tack.dataset.polyhedra import PolygonalTopology, PolyhedralTopology

    # Polyhedra beside shapes (a mixed topology) are clipped as clip clips them.
    polyhedral = getattr(data.topology, "has_polyhedra", False) or (
        isinstance(data.topology, PolyhedralTopology)
        and not isinstance(data.topology, PolygonalTopology))
    if not polyhedral and not getattr(data.topology, "reference_cells", True):
        raise NotImplementedError("isovolume takes cells of the linear shapes or polyhedra, "
                                  "not polygons or polylines")
    implicit = hasattr(by, "value") and not isinstance(by, (str, Field))
    field = implicit_values(data, by) if implicit else _field(data, by)
    if arrays.width_of(field.values):
        raise TypeError("isovolume needs a scalar field")
    lower = _in_unit_of(field, lower, "isovolume's lower")
    upper = _in_unit_of(field, upper, "isovolume's upper")
    if lower == upper:
        raise ValueError(f"isovolume's lower and upper are both {lower}: a range of no "
                         "width keeps only flat cells; contour gives the surface at a value")
    if not lower < upper:
        raise ValueError(f"isovolume's lower ({lower}) is above its upper ({upper})")
    if tolerance is not None:
        tolerance = _in_unit_of(field, tolerance, "isovolume's tolerance")
    # By identity, deliberately: a Field equal to one the dataset holds, but another
    # object, joins as a second copy under _RANGE, which costs a reference, not a copy,
    # and leaves with the clips; comparing values to find it would cost a pass over them.
    name = next((k for k, f in data.fields.items() if f is field), None)
    kept = None if fields is None else selected(data, fields)
    # A clip drops integer point labels when it interpolates. Keep a private
    # floating copy of an integer range scalar for clipping the second end.
    point_data = isinstance(field.space, H1) or (isinstance(field.space, Values)
                                                and field.space.on == "points")
    if point_data and arrays.dtype_of(field.values) not in (tack.f32, tack.f64):
        field = Field(field.space, arrays.Cast(field.values, tack.f32), unit=field.unit)
        name = None
    if name is None:
        # The range's field joins the dataset for the clips, and leaves with them.
        name = _RANGE
        while data.fields.named(name):
            name += "_"
        if fields is None:
            kept = list(data.fields)
        data = DataSet(data.topology, data.geometry, fields={**data.fields, name: field},
                       sets=dict(data.sets), ghosts=data.ghosts, global_ids=data.global_ids,
                       **data._frame())
    with_range = None if kept is None else [*kept, name]
    refines = not polyhedral and (subdivides(data, field) or tolerance is not None
                                  or (subdivision is not None and subdivision > 1))
    if not refines:
        if _ONE_PASS:
            # Hexahedra or quads numbered along the axes: both clips in one pass
            # (_isovolume_structured), the same cells and points.
            from tack.dataset.algorithms._isovolume_structured import isovolume_structured

            joined = isovolume_structured(data, name, lower, upper, with_range, kept)
            if joined is not None:
                return joined
        first = clip(data, name, lower, False, with_range)
        remaining = None if kept is None else [k for k in kept if k in first.fields]
        return clip(first, name, upper, True, remaining)
    if _masks(data)[1]:
        data = visible(data)
    field = data.fields[name]
    levels = tack.array(np.asarray([lower, upper], arrays.dtype_of(field.values).numpy_dtype))

    def both_ends(refined, cut, carried):
        from tack.dataset.algorithms._crossings import Chained

        first = clip(refined, cut, lower, False, None if carried is None else [*carried, cut])
        crossings = getattr(refined, "_crossings", None)
        if crossings is not None and crossings.placed is not None:
            first._crossings = Chained(crossings, crossings.placed, refined, first, cut,
                                       upper)
        return clip(first, cut, upper, True, carried)

    return split_by_range(data, field, lower, upper, subdivision, tolerance, kept, both_ends,
                          levels if exact else None)
