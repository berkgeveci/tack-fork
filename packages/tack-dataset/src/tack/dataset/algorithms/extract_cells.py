# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``extract_cells``: the cells with the given ids (a host array, an integer field, or a cell set), with only the points they use; cells keep their order, not the order given."""

import numpy as np

import tack
from tack.dataset import ids
from tack.dataset.algorithms._extract import _keep_cells
from tack.runtime.dispatch import on_inputs_device

__all__ = ['extract_cells']


@tack.kernel
def _flag_ids(ids, flags):
    for i in range(ids.shape[0]):
        flags[ids[i]] = 1


@on_inputs_device
def extract_cells(data, cells, fields=None, level=None, level_field=False):
    """The cells with the given ids (a host array, an integer field, or a cell
    ``Set`` or its name in ``data.sets``), with only the points they use; cells
    keep their order, not the order given.

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one ``level``'s):
    ``cells`` are the box set's cell ids, its boxes' cells end to end; one dataset (one a rank over MPI), each cell's level on request
    (``level_field=True``).
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(extract_cells, data, None, (cells,), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    from tack.dataset.sets import Set

    if isinstance(cells, str):
        cells = data.sets[cells]
    if isinstance(cells, Set):
        if cells.on != "cells" or cells.topology is not data.topology:
            raise ValueError(f"extract_cells takes a set of this dataset's cells, not a "
                             f"set of {cells.on}" + ("" if cells.topology is data.topology
                                                    else " of another topology"))
        cells = cells.ids
    if not hasattr(cells, "numpy"):
        values = np.asarray(cells).reshape(-1)
        if values.size and not np.issubdtype(values.dtype, np.integer):
            raise TypeError("cell ids must be integers")
        cells = values
    chosen = ids.as_ids(cells, data.id_dtype)
    keep = tack.zeros((data.num_cells,), tack.i32)
    if chosen.shape[0]:
        ids.check_bounds(chosen, data.num_cells, "cell")
        _flag_ids(chosen, keep)
    return _keep_cells(data, keep, fields)
