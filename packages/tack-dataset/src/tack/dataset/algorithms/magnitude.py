# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``magnitude``: each vector's length (Viskores' VectorMagnitude)."""

import tack
from tack.arrays import size_of, width_of
from tack.dataset.algorithms._common import _converted, _field, _floating_dtype, _scalars
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['magnitude']


@tack.kernel
def _magnitudes(values, out):
    for i in range(out.shape[0]):
        out[i] = values[i].norm()


@tack.kernel
def _magnitudes_by_box(cells, values, out):
    # _magnitudes reading each cell in its box by (i, j, k) (prototype: a box set's
    # table of per-box arrays).
    for c in cells:
        out[cells.entity_id(c)] = values.get_box_cell(cells.point_box(c),
                                                      cells.cell_index(c)).norm()


@on_inputs_device
def magnitude(data, field, level=None):
    """Each vector's length (Viskores' VectorMagnitude): a scalar field in the
    space and unit of ``field``, a vector field or its name. The values convert
    to f32 first, or stay f64, so integer vectors give floating-point lengths.

    Of an ``AMRDataSet`` (``field`` by name), over its box set (``amr.box_set()``, or
    one ``level``'s): every box at once, a field on the set, which
    ``amr.with_field(name, field)`` puts on the boxes."""
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [field] if isinstance(field, str) else [], level)
    field = _field(data, field)
    if not width_of(field.values):
        raise TypeError("magnitude takes a vector field")
    n = size_of(field.values)
    dtype = _floating_dtype(field.values)
    out = _scalars(n, dtype)
    from tack.dataset.box_set import reads_by_box
    from tack.dataset.spaces import Constant

    if n and isinstance(field.space, Constant) and reads_by_box(field, dtype):
        for group in data.topology.groups():
            if group.count:
                _magnitudes_by_box(group.view(), field.values, out)
    elif n:
        _magnitudes(_converted(field.values, dtype), out)
    return Field(field.space, out, field.unit)
