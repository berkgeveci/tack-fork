# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``mask``: every ``stride``-th cell (0, stride, 2 * stride, ...), as Viskores' ``Mask``."""

import tack
from tack.dataset.algorithms._extract import _every, _keep_cells
from tack.runtime.dispatch import on_inputs_device

__all__ = ['mask']


@on_inputs_device
def mask(data, stride, fields=None, level=None, level_field=False):
    """Every ``stride``-th cell (0, stride, 2 * stride, ...), as Viskores' ``Mask``,
    with only the points they use: fields carry as ``threshold`` carries them.
    ``mask_points`` is its point twin.

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one ``level``'s):
    every ``stride``-th cell of the set, its boxes' cells end to end -- not of each box,
    as masking each box would take them; one dataset, over MPI ranks one a rank.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(mask, data, None, (stride,), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    if int(stride) < 1:
        raise ValueError(f"stride must be at least 1, not {stride!r}")
    keep = tack.empty((data.num_cells,), tack.i32)
    if data.num_cells:
        _every(keep, int(stride))
    return _keep_cells(data, keep, fields)
