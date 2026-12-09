# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tetrahedralize``: every 3D cell as tetrahedra that meet face to face, as VTK's vtkDataSetTriangleFilter makes them (a structured grid's hexahedra in 5, alternating; a hexahedron or voxel of any other topology in 6, a wedge in 3, a pyramid in 2); other cells, and hidden or refined ones, are left out. The points are the same; cell fields go to each cell's tetrahedra."""

from tack.dataset.algorithms._refine import _split
from tack.runtime.dispatch import on_inputs_device

__all__ = ['tetrahedralize']


@on_inputs_device
def tetrahedralize(data, fields=None, level=None, level_field=False):
    """Every 3D cell as tetrahedra that meet face to face: two cells sharing a face
    split it along one diagonal, as VTK's vtkDataSetTriangleFilter does. A
    structured grid's hexahedra take 5 each, the two mirror splits alternating
    with the parity of (i, j, k) in the whole grid (the topology's ``offset``
    added); any other cell is the cone from its corner of smallest point id --
    global id, where ``data`` has global ids -- over the faces without it, each
    quadrilateral face split from its own smallest corner (a hexahedron or
    voxel in 6, a wedge in 3, a pyramid in 2), which fills a convex cell. So
    the pieces of a partitioned dataset split the faces they share alike too. Other cells are left out. The
    points are the same; cell fields go to each cell's tetrahedra.

    Polyhedra beside the shapes (a mixed topology) are cones from a point each
    adds at its points' mean, over its faces: a triangle as it is, a quad split
    from its corner of smallest rank as the shapes split theirs (so a shape
    beside it splits the face alike), a face of five points or more fanned from
    a point at its points' mean, which both its cells add once. These are the
    tetrahedra Tack's polyhedral interpolation is linear on, apart from the
    quads' split; the added points come after the input's, their values the
    means of the points they average.

    Hidden and refined cells make no tetrahedra, and the others split as they
    would without them: an AMR box's hexahedra in 5, as its finer and coarser
    neighbours'. The points stay all of ``data``'s, those only hidden cells use
    included.

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one ``level``'s;
    ``level_field`` gives each tetrahedron its cell's level): each box's hexahedra in 5
    by the parity of their place in the box's level, as the box alone splits them;
    one dataset, over MPI ranks one a rank.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(tetrahedralize, data, None, (), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    if not getattr(data.topology, "reference_cells", True) and not data.topology.mixed:
        raise NotImplementedError("tetrahedralize takes cells of the linear shapes")
    return _split(data, "tetrahedra", fields)
