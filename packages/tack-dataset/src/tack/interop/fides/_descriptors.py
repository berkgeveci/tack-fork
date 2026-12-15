# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The finite-element IR's array descriptors as Tack's implicit arrays.

Where the IR expects an array, the finite-element model may give a descriptor
instead: a node with a ``kind`` and its parameters, resolved for the partition
(Fides' ``docs/dev/finite-element.md``, "Array descriptors"). Each kind is the
implicit array of ``tack.arrays`` that computes the same values where they are
read: ``soa`` ``Components``, ``constant`` a ``ConstantArray``, ``counting`` a
``CountingArray``, ``uniform`` ``UniformCoordinates``, ``cartesian`` a
``CartesianProduct``, ``view`` a ``View``, ``strided`` ``Strided``,
``permutation`` a ``Permutation``, ``concatenate`` ``Concatenate``. A base the
IR binds once (a view's, shared by several slots) is one Tack array.

What ``tack.arrays`` cannot say is computed by Fides (``fides.Data.materialize``)
into an array of its own: a slot that regroups a descriptor's values into
tuples of another width, a strided read of tuples, ``soa`` of more than four
components."""

import numpy as np

import tack

from ._tree import shared

#: Fides' element type names.
_DTYPES = {"float32": "f32", "float64": "f64", "int8": "i8", "int16": "i16", "int32": "i32",
           "int64": "i64", "uint8": "u8", "uint16": "u16", "uint32": "u32", "uint64": "u64"}


def is_descriptor(tree, key):
    """Whether the array at ``key`` is a descriptor (a node with a ``kind``), not a leaf."""
    return tree.has(f"{key}/kind")


def _dtype(name):
    return getattr(tack, _DTYPES[name])


def _int(tree, key, default=None):
    v = tree.value(key, default)
    return default if v is None else int(v)


def _floats(tree, key):
    v = tree.value(key)
    return None if v is None else np.asarray(v, np.float64).reshape(-1)


def array(tree, key, dtype=None):
    """The array at ``key`` (a leaf or a descriptor) as a Tack array or implicit
    array, sharing the IR's memory; ``dtype`` converts floating-point values (a
    copy, for a leaf)."""
    if not is_descriptor(tree, key):
        return tree.array(key, dtype)
    d = tree[key]
    sliced = slice_of(d)
    if sliced is not None:
        return shared(sliced, tree.owner, dtype)
    values = _resolve(d)
    width = int(d.value("num_components", 1) or 1)
    tuples = d.value("num_tuples")
    if (values is None or (tack.arrays.width_of(values) or 1) != width
            or (tuples is not None and tack.arrays.size_of(values) != int(tuples))):
        values = _materialized(tree, key)           # regrouped by the slot, or no kind of Tack's
    if dtype is not None and tack.arrays.dtype_of(values) in (tack.f32, tack.f64) \
            and tack.arrays.dtype_of(values) != dtype:
        values = tack.arrays.Cast(values, dtype)
    return values


def slice_of(d):
    """A ``view`` of a stored array as a NumPy slice of its memory, in the tuples the
    slot regroups it into; ``None`` for any other descriptor."""
    if d.string("kind") != "view" or is_descriptor(d, "base"):
        return None
    base = d.host("base")
    start = _int(d, "start", 0)
    size = _int(d, "size")
    part = base[start:] if size is None else base[start:start + size]
    width = int(d.value("num_components", 1) or 1)
    tuples = d.value("num_tuples")
    flat = part.reshape(-1)
    if tuples is not None and flat.size != int(tuples) * width:
        return None
    return flat.reshape(-1, width) if width > 1 else flat


def host(tree, key):
    """The array at ``key`` as a NumPy array of its values, ``(n,)`` or ``(n, k)``: a
    leaf's memory (or a slice of it, for a view), a descriptor's values computed."""
    if not is_descriptor(tree, key):
        return tree.host(key)
    sliced = slice_of(tree[key])
    if sliced is not None:
        return sliced
    values = tack.arrays.to_host(tack.arrays.materialize(array(tree, key)))
    return np.asarray(values)


def _materialized(tree, key):
    """The descriptor at ``key`` computed by Fides into an array of its own."""
    owner = tree.owner
    if not hasattr(owner, "materialize"):
        raise NotImplementedError(
            f"the array descriptor at {tree.full(key)!r} ({tree.string(key + '/kind')}) "
            "has no implicit array of Tack's: read the IR through fides (whose "
            "Data.materialize computes it), not as a bare conduit.Node")
    values = np.asarray(owner.materialize(tree.full(key)))
    return shared(np.ascontiguousarray(values), None)


def _part(tree, key):
    """A descriptor's child array (``base``, ``ids``, ``[i]/values``), itself a leaf
    or a descriptor, or ``None`` where Tack cannot read it as it is."""
    if is_descriptor(tree, key):
        return _resolve(tree[key])
    return tree.array(key)


def _resolve(d):
    """A descriptor node as a Tack implicit array, or ``None`` where there is none."""
    from tack.arrays import (
        CartesianProduct,
        Components,
        Concatenate,
        ConstantArray,
        CountingArray,
        Permutation,
        Strided,
        UniformCoordinates,
        View,
    )

    kind = d.string("kind")
    dtype = _dtype(d.string("dtype")) if d.has("dtype") else None
    if kind == "constant":
        value = d.host("value")
        return ConstantArray(value.reshape(-1) if value.size > 1 else value.reshape(-1)[0],
                             _int(d, "size"), dtype=dtype)
    if kind == "counting":
        start = d.value("start", 0.0)
        step = d.value("step", 1.0)
        if dtype is not None and dtype.numpy_dtype.kind in "iu":
            start, step = int(start), int(step)
        return CountingArray(_int(d, "size"), start=start, step=step, dtype=dtype)
    if kind == "uniform":
        dims = [int(x) for x in np.asarray(d.value("dims")).reshape(-1)]
        origin = _floats(d, "origin")
        spacing = _floats(d, "spacing")
        direction = _floats(d, "direction")
        return UniformCoordinates(dims, (0.0, 0.0, 0.0) if origin is None else origin,
                                  (1.0, 1.0, 1.0) if spacing is None else spacing,
                                  None if direction is None else direction.reshape(3, 3),
                                  dtype=dtype or tack.f64)
    if kind == "cartesian":
        axes = [np.asarray(host(a, "values"), np.float64) for a in d.children("axes")]
        return CartesianProduct(*axes, dtype=dtype or tack.f64)
    if kind == "soa":
        parts = [_part(c, "values") for c in d.children("components")]
        if any(p is None for p in parts) or not 2 <= len(parts) <= 4:
            return None
        return Components(*parts)
    if kind == "concatenate":
        parts = [_part(c, "values") for c in d.children("parts")]
        if any(p is None for p in parts):
            return None
        return parts[0] if len(parts) == 1 else Concatenate(*parts)
    base = _part(d, "base")
    if base is None:
        return None
    if kind == "view":
        size = _int(d, "size")
        start = _int(d, "start", 0)
        return View(base, start, tack.arrays.size_of(base) - start if size is None else size)
    if kind == "strided":
        if tack.arrays.width_of(base):
            return None                                     # tuples: Fides computes them
        return Strided(base, _int(d, "stride"), _int(d, "offset", 0), _int(d, "size"))
    if kind == "permutation":
        ids = _part(d, "ids")
        return None if ids is None else Permutation(ids, base)
    raise ValueError(f"an array descriptor of kind {kind!r}")
