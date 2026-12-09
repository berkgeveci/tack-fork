# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``dot``: ``a . b`` at every value of two vector fields of one width and space."""

import tack
from tack import arrays
from tack.arrays import materialize, width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _field, _same_dtype, _same_space, _scalars
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['dot']


@tack.kernel
def _dots(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i].dot(b[i])


@on_inputs_device
def dot(data, a, b, level=None):
    """``a . b`` at every value of two vector fields ``a`` and ``b`` (fields or
    names) of one width, dtype and space: a scalar field in that space and
    dtype (``tack.arrays.Cast`` converts one first). Its unit is the product of
    theirs, by its SI name where it has one (``"N"`` times ``"m"`` is ``"J"``).

    Of an ``AMRDataSet`` (``a`` and ``b`` by name), over its box set (``amr.box_set()``, or one
    ``level``'s): every box at once, each box's own, bit for bit; a field result
    is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [n for n in (a, b) if isinstance(n, str)], level)
    a, b = _field(data, a), _field(data, b)
    space, n = _same_space(a, b)
    if not width_of(a.values) or width_of(a.values) != width_of(b.values):
        raise TypeError("dot takes two vector fields of one width")
    _same_dtype("dot", a, b)
    out = _scalars(n, arrays.dtype_of(a.values))
    if n:
        _dots(materialize(a.values), materialize(b.values), out)
    return Field(space, out, units.named(units.derived(a.unit, b.unit)))
