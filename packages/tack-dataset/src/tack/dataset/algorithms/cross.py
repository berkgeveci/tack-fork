# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``cross``: ``a x b`` at every value of two 3-vector fields in one space."""

import tack
from tack import arrays
from tack.arrays import materialize, width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _field, _same_dtype, _same_space, _vectors
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['cross']


@tack.kernel
def _crosses(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i].cross(b[i])


@on_inputs_device
def cross(data, a, b, level=None):
    """``a x b`` at every value of two 3-vector fields ``a`` and ``b`` (fields
    or names) of one dtype and space: a 3-vector field in that space and dtype
    (``tack.arrays.Cast`` converts one first). Its unit is the product of
    theirs, by its SI name where it has one.

    Of an ``AMRDataSet`` (``a`` and ``b`` by name), over its box set (``amr.box_set()``, or one
    ``level``'s): every box at once, each box's own, bit for bit; a field result
    is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [n for n in (a, b) if isinstance(n, str)], level)
    a, b = _field(data, a), _field(data, b)
    space, n = _same_space(a, b)
    if width_of(a.values) != 3 or width_of(b.values) != 3:
        raise TypeError("cross takes two 3-vector fields")
    _same_dtype("cross", a, b)
    out = _vectors(n, arrays.dtype_of(a.values))
    if n:
        _crosses(materialize(a.values), materialize(b.values), out)
    return Field(space, out, units.named(units.derived(a.unit, b.unit)))
