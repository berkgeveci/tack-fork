# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``mask_points``: every ``stride``-th point (0, stride, 2 * stride, ...) as vertex cells, as Viskores' ``MaskPoints``."""

import tack
from tack.dataset.algorithms._extract import _every, _keep_points
from tack.runtime.dispatch import on_inputs_device

__all__ = ['mask_points']


@on_inputs_device
def mask_points(data, stride, fields=None, level=None, level_field=False):
    """Every ``stride``-th point (0, stride, 2 * stride, ...) as vertex cells, as
    Viskores' ``MaskPoints``.

    The point twin of ``mask``: the points as vertex cells, with point fields
    carried and cell fields left behind (a vertex cell has no cell of the input).

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one ``level``'s):
    every ``stride``-th point of the set, its boxes' points end to end -- not of each
    box; one dataset, over MPI ranks one a rank.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(mask_points, data, None, (stride,), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    if int(stride) < 1:
        raise ValueError(f"stride must be at least 1, not {stride!r}")
    flags = tack.empty((data.num_points,), tack.i32)
    if data.num_points:
        _every(flags, int(stride))
    return _keep_points(data, flags, fields)
