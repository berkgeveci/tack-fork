# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``extract_geometry``: the whole cells inside ``function``'s region (all their points at or below zero), or, with ``inside=False``, outside it (all above); with ``boundary``, also the cells it cuts (some point on the kept side). Cells are not split -- that is clip. Points are compacted and fields carried, as by ``threshold``."""

import numpy as np

from tack.dataset.algorithms._extract import _complement, _keep_cells
from tack.dataset.algorithms.implicit_values import implicit_values
from tack.dataset.algorithms.threshold import _threshold_flags, threshold
from tack.runtime.dispatch import on_inputs_device

__all__ = ['extract_geometry']


@on_inputs_device
def extract_geometry(data, function, inside=True, boundary=False, fields=None, level=None,
                     level_field=False):
    """The whole cells inside ``function``'s region (all their points at or below zero),
    or, with ``inside=False``, outside it (all above); with ``boundary``, also the
    cells it cuts (some point on the kept side). Cells are not split -- that is
    clip. Points are compacted and fields carried, as by ``threshold``.

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one ``level``'s): the
    boxes' cells, refined cells left out, as each box gives them; one dataset (one a rank over MPI), each cell's level on request
    (``level_field=True``).
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(extract_geometry, data, None, (function, inside, boundary), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")

    values = implicit_values(data, function)
    if inside:
        return threshold(data, values, -np.inf, 0.0, all_points=not boundary, fields=fields)
    # Outside is what is not inside, exactly: all points above zero is no point at
    # or below it, and some point above is not all at or below.
    keep = _threshold_flags(data, values, -np.inf, 0.0, all_points=boundary)
    _complement(keep)
    return _keep_cells(data, keep, fields)
