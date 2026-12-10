# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Arrays: values apart from how they are stored -- stored, or computed from the index.

An array is a Tack array (``tack.empty``, ``tack.array``), stored
explicitly, or an implicit array, which computes each value from its index
and stores next to nothing. Implicit arrays compose: a permutation of a
concatenation of a counting array is an array, to any depth. Every one is
indexable in kernels as a stored array is -- ``a[k]``, ``len(a)`` -- so a
kernel written for stored arrays takes them as they are, compiled for each;
``tack.dataset`` fields hold them as their values.

=======================================  ========================  ====================================
Tack                                     VTK                       Viskores
=======================================  ========================  ====================================
``ConstantArray(value, size)``           ``vtkConstantArray``      ``ArrayHandleConstant``
``CountingArray(size, start, step)``     ``vtkAffineArray``        ``ArrayHandleCounting``
``CartesianProduct(x, y, z)``            ``vtkStructuredPointArray``  ``ArrayHandleCartesianProduct``
``UniformCoordinates(dims, origin,       ``vtkStructuredPointArray``  ``ArrayHandleUniformPointCoordinates``
spacing, direction)``                    (image data)
``Permutation(ids, base)``               ``vtkIndexedArray``       ``ArrayHandlePermutation``
``Concatenate(a, b, ...)``               ``vtkCompositeArray``     ``ArrayHandleConcatenate``
``Strided(values, stride, offset)``      ``vtkStridedArray``       ``ArrayHandleStride``
``View(base, start, size)``              --                        ``ArrayHandleView``
``ExtractComponent(base, c)``            --                        ``ArrayHandleExtractComponent``
``Components(a, b, ...)``                --                        ``ArrayHandleCompositeVector``
``Function(func, size, dtype)``          ``vtkStdFunctionArray``   ``ArrayHandleImplicit``
``Transform(func, base)``                --                        ``ArrayHandleTransform``
``Cast(base, dtype)``                    --                        ``ArrayHandleCast``
``RandomUniform``, ``RandomNormal``      --                        ``ArrayHandleRandomUniformReal``,
                                                                   ``ArrayHandleRandomStandardNormal``
=======================================  ========================  ====================================

An implicit array is a ``@tack.device_class`` template with ``get(k)``,
value ``k`` (``__getitem__`` calls it, and ``__len__`` reads ``length``),
and grid points also with ``get_ijk(ijk)``, the point at
``(i, j, k)``, which a structured grid's cells use to skip splitting a flat
index. An array holding arrays reaches them as ``self.base.get(k)``; the
templates nest, so a composed array compiles to the expression one would
write by hand. A field's view holds the array (``views._ArrayStorage``) and
reads it through ``self.array.get(k)``; kernels never see the difference.
Unlike VTK's ``std::function`` arrays, a ``Function`` or ``Transform`` is a
``@tack.func``, so it runs in the kernel on every backend.

An array's size, width (components per value, or None) and dtype are kept
beside it, not as attributes a kernel would receive (only ``length``, for
``len(a)``, is one): ``size_of``,
``width_of``, ``dtype_of`` and ``to_host`` answer for any array, explicit or
implicit, and ``materialize`` stores one, by a kernel.
"""

import math

import os

import numpy as np

import tack
from tack import random
from tack.lang.array import Array as _DeviceArray
from tack.lang.func import Func

__all__ = ["CartesianProduct", "Cast", "Components", "Concatenate", "ConstantArray",
           "CountingArray", "ExtractComponent", "Function", "Permutation", "RandomNormal",
           "RandomUniform", "Strided", "Transform", "UniformCoordinates", "View", "dtype_of",
           "materialize", "size_of", "to_host", "width_of"]


class _Implicit:
    """What every implicit array has: ``size``, ``width`` (components per value, or
    None for scalars) and ``dtype``, kept as underscored attributes so that a
    kernel holding the array does not receive them."""

    _width = None

    @property
    def size(self):
        return self._size

    @property
    def width(self):
        return self._width

    @property
    def dtype(self):
        return self._dtype

    # Python's indexing protocol, so a kernel indexes any array as it does a
    # stored one: ``a[k]`` is ``get(k)``, ``len(a)`` its length; and the host does
    # too, as it reads one element of an Array.
    @tack.func
    def __getitem__(self, k):
        return self.get(k)

    @__getitem__.host
    def __getitem__(self, k):
        """Value ``k``, read from the host: a Python number, or a NumPy array of a
        vector's components, computed by a one-thread kernel where the array is
        (each read is a launch, so many values are read with ``to_host``).
        Negative ``k`` counts from the end."""
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise TypeError(f"an implicit array takes one integer index on the host, not "
                            f"{k!r}; to read many values use tack.arrays.to_host()")
        n = self._size
        if not -n <= int(k) < n:
            raise IndexError(f"index {k} is out of range for an implicit array of {n} values")
        out = tack.empty((1,), element_type(self), device=self._device)
        _read_one(self, int(k) % n, out)
        value = out.numpy()[0]
        return value.item() if self._width is None else value

    @tack.func
    def __len__(self):
        return self.length

    @__len__.host
    def __len__(self):
        return self._size

    def __iter__(self):
        raise TypeError("an implicit array is not iterated by element from the host; "
                        "iterate over tack.arrays.to_host()")

    @property
    def _device(self):
        """The backend of the arrays this one holds, or None for one that holds
        none: where it is read, and where `materialize` stores it."""
        for value in vars(self).values():
            dev = getattr(value, "_device", None)
            if dev is not None:
                return dev
        return None

    @property
    def device(self):
        """The `tack.Device` of the arrays this one holds; the default device for
        one that holds none."""
        from tack.runtime.dispatch import as_device, get_backend
        return as_device(self._device or get_backend())

    def to_device(self, device):
        """This array, reading from ``device``: a copy with every array it holds
        copied there (an implicit array it holds moved the same way); the
        parameters it keeps as numbers are the same. One that holds no array
        belongs to no device and is returned as it is."""
        if self._device is None:
            return self
        import copy
        held = {name: value.to_device(device) for name, value in vars(self).items()
                if isinstance(value, (_Implicit, _DeviceArray)) and value._device is not None}
        if all(held[name] is getattr(self, name) for name in held):
            return self                       # already readable there
        moved = copy.copy(self)
        for name, value in held.items():
            setattr(moved, name, value)
        return moved

    # Reductions compute the values into a temporary array and reduce it as a
    # stored array is reduced, so they share its semantics exactly: float
    # extrema propagate NaNs, integer sums wrap in 64 bits.
    def sum(self):
        """The sum of every component, as ``Array.sum``."""
        return materialize(self).sum()

    def min(self):
        """The least component, as ``Array.min``."""
        return materialize(self).min()

    def max(self):
        """The greatest component, as ``Array.max``."""
        return materialize(self).max()

    def mean(self):
        """The mean of every component, as ``Array.mean``."""
        return materialize(self).mean()

    def numpy(self):
        """The values as a host array: ``(size,)``, or ``(size, width)`` for vectors."""
        return to_host(materialize(self))

    def __array__(self, dtype=None, copy=None):
        """``np.asarray(values)``: the values computed on the host."""
        if copy is False:
            raise ValueError("an implicit array cannot be viewed by NumPy without a copy")
        values = self.numpy()
        return values if dtype is None else values.astype(dtype, copy=False)

    def __repr__(self):
        return type(self).__name__


def _integer(value, what):
    """``value`` as an ``int`` where an index, a count or a size is meant: a Python or
    NumPy integer. Anything else is refused rather than truncated: a float there
    is a mistake (arguments in the wrong order, a size computed in floats), which
    ``int()`` would hide."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{what} is an integer, not {value!r}")
    return int(value)


def _metadata(array, size, width, dtype):
    from tack.runtime.dispatch import same_device

    # An implicit array lives where the arrays it holds do, so they must
    # share one device's memory (what `materialize` and kernels read).
    same_device(type(array).__name__, vars(array).values())
    size = _integer(size, f"{type(array).__name__}'s size")
    array._size, array._width, array._dtype = size, width, dtype
    # The length again, as an attribute a kernel receives, for `len(a)`.
    array.length = size


@tack.device_class
class _Explicit(_Implicit):
    """A device array, where an array holds an array: value ``k`` is ``values[k]``."""

    def __init__(self, values):
        self.values = values
        _metadata(self, size_of(values), width_of(values), dtype_of(values))

    @tack.func
    def get(self, k):
        return self.values[k]

    @tack.func
    def __setitem__(self, k, v):
        self.values[k] = v


def _operand(values, device=None):
    """``values`` as an array another array can hold: an implicit array as it is, a
    device array wrapped, anything else stored first (on ``device``, by default
    the default device)."""
    if isinstance(values, _Implicit):
        return values
    if isinstance(values, _DeviceArray):
        return _Explicit(values)
    host = np.asarray(values)
    if host.dtype.kind in "iu":
        # From the least and greatest values: abs() of the i64 minimum wraps, and
        # a u64 value past 2**63 needs u64, not i64.
        from tack.lang.types import integer_type_for_range

        dtype = integer_type_for_range(host.min(), host.max()) if host.size else tack.i32
    else:
        dtype = tack.get_default_float()
    return _Explicit(_store(host, dtype, device))


def _operands(*values):
    """Several operands of one array: host data is stored where the device arrays
    among them are, so an array of arrays on another device can take a list."""
    device = next((v._device for v in values if getattr(v, "_device", None) is not None),
                  None)
    return [_operand(v, device) for v in values]


def _store(host, dtype, device=None):
    host = np.ascontiguousarray(host, dtype=dtype.numpy_dtype)
    if host.ndim == 2:
        field = tack.empty((host.shape[0],), tack.vec(host.shape[1], dtype), device=device)
    else:
        field = tack.empty(host.shape, dtype, device=device)
    if host.size:
        tack.copyto(field, host)
    return field


# ── Constants and sequences ─────────────────────────────────────────

@tack.device_class
class ConstantArray(_Implicit):
    """``size`` copies of ``value``: a scalar, or a vector (a sequence of components),
    as VTK's constant arrays of several components. ``dtype`` defaults to i32 for
    integers and the default float type (``tack.get_default_float()``) otherwise; the value is kept in a one-element field of it,
    so it is exactly that type in the kernel, on ``device`` (by default the
    default device)."""

    def __init__(self, value, size, dtype=None, device=None):
        host = np.asarray(value)
        if dtype is None:
            dtype = tack.i32 if host.dtype.kind in "iu" else tack.get_default_float()
        self.value = _store(host.reshape(1, -1) if host.ndim else host.reshape(1), dtype,
                            device)
        _metadata(self, size, host.shape[0] if host.ndim else None, dtype)

    @tack.func
    def get(self, k):
        return self.value[0]


@tack.device_class
class CountingArray(_Implicit):
    """``start + step * index`` for ``index < size`` (VTK's affine array): integers are
    ``dtype``, by default i32 unless a value needs i64 (ids past ``2**31 - 1``),
    else the default float type."""

    def __init__(self, size, start=0, step=1, dtype=None):
        self.start = start
        self.step = step
        size = _integer(size, "CountingArray's size")
        integral = all(isinstance(v, (int, np.integer)) for v in (start, step))
        if dtype is None and integral:
            from tack.lang.types import integer_type_for_range

            dtype = integer_type_for_range(start, start + step * max(size - 1, 0))
        _metadata(self, size, None, dtype or tack.get_default_float())
        if self.dtype == tack.u64 and type(self) is CountingArray:
            self.__class__ = _UnsignedCounting

    @tack.func
    def get(self, k):
        return self.start + self.step * k

    def numpy(self):
        dtype = np.dtype(self.dtype.numpy_dtype)
        if dtype.kind not in "iu":
            return (self.start + self.step * np.arange(self.size)).astype(dtype)
        # In the type itself, wrapping as a kernel's integers do: a start past what
        # NumPy's default integer holds (2**63 as u64) overflowed converting.
        bits = 8 * dtype.itemsize
        def held(v):
            v = int(v) % (1 << bits)
            return np.array(v - (1 << bits) if dtype.kind == "i" and v >> (bits - 1) else v,
                            dtype)
        with np.errstate(over="ignore"):
            return np.arange(self.size, dtype=dtype) * held(self.step) + held(self.start)


@tack.device_class
class _UnsignedCounting(CountingArray):
    """A ``CountingArray`` of u64 values, computed in u64: a start past 2**63 beside
    a signed index would mix signed and unsigned."""

    @tack.func
    def get(self, k):
        return tack.u64(self.start) + tack.u64(self.step) * tack.u64(k)


# ── Grid points ─────────────────────────────────────────────────────

@tack.device_class
class CartesianProduct(_Implicit):
    """The points of a grid whose lines run along the axes: ``(x[i], y[j], z[k])`` at
    index ``i + nx * (j + ny * k)``. Only the three axes are stored, host axes in
    ``dtype`` (by default the default float type)."""

    def __init__(self, x, y=(0.0,), z=(0.0,), dtype=None, device=None):
        dtype = tack.get_default_float() if dtype is None else dtype
        if device is None:      # host axes go where the device axes are
            device = next((a._device for a in (x, y, z) if isinstance(a, _DeviceArray)), None)
        self.xs, self.ys, self.zs = (self._axis(a, dtype, device) for a in (x, y, z))
        self.dims = (self.xs.shape[0], self.ys.shape[0], self.zs.shape[0])
        self.px, self.py = self.dims[0], self.dims[1]
        _metadata(self, math.prod(self.dims), 3, dtype)

    @staticmethod
    def _axis(values, dtype, device=None):
        if isinstance(values, _DeviceArray):
            return values
        return _store(np.asarray(values).reshape(-1), dtype, device)

    x = property(lambda self: self.xs)
    y = property(lambda self: self.ys)
    z = property(lambda self: self.zs)

    @property
    def point_dims(self):
        """``dims`` without trailing ones: the dimensions of the grid of cells."""
        return _point_dims(self.dims)

    def __repr__(self):
        return f"CartesianProduct of axes of {' x '.join(map(str, self.dims))}"

    @tack.func
    def get(self, p):
        rest = p // self.px
        return [self.xs[p - rest * self.px], self.ys[rest % self.py], self.zs[rest // self.py]]

    @tack.func
    def get_ijk(self, at):
        return [self.xs[at[0]], self.ys[at[1]], self.zs[at[2]]]

    def numpy(self):
        z, y, x = np.meshgrid(self.zs.numpy(), self.ys.numpy(), self.xs.numpy(),
                              indexing="ij")
        return np.stack([x, y, z], axis=-1).reshape(-1, 3)


def _point_dims(dims):
    dims = list(dims)
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return tuple(dims)


def _three(values, fill, what):
    """Up to three numbers as three floats, the missing ones ``fill``."""
    if type(values) in (tuple, list) and all(type(v) in (int, float) for v in values):
        values = tuple(float(v) for v in values)        # plain numbers: no NumPy
    else:
        values = tuple(float(v) for v in np.asarray(values, float).reshape(-1))
    if not 1 <= len(values) <= 3:
        raise ValueError(f"an image's {what} has one to three values, not {len(values)}")
    return values + (fill,) * (3 - len(values))


#: An unoriented image's direction matrix, one for every image (read only): an AMR
#: hierarchy has an image a box.
_EYE3 = np.eye(3)
_EYE3.flags.writeable = False


def _identity(dtype, device):
    """A 3 x 3 identity of ``dtype`` on ``device``, one a type and device: an
    unoriented image's ``direction``. Kept on the backend, so it goes with it."""
    from tack.runtime.dispatch import as_device, backend_of

    backend = backend_of(device)
    kept = backend.__dict__.setdefault("_tack_identities", {})
    found = kept.get(dtype)
    if found is None:
        found = kept[dtype] = _store(np.eye(3).reshape(-1), dtype, as_device(backend))
    return found


@tack.device_class
class UniformCoordinates(_Implicit):
    """The points of an image: ``origin + direction @ ((i, j, k) * spacing)`` at index
    ``i + nx * (j + ny * k)``, as VTK's image data (with its direction matrix) and
    Viskores' uniform point coordinates. Nothing per point is stored.

    ``dims`` has one to three sizes; ``origin`` and ``spacing`` as many values
    or three, the rest taken as 0 and 1, and ``direction`` is 3 x 3 or, for a
    2D image, 2 x 2. Positions are ``dtype``, by default the default float type."""

    ORIENTED = 0                              # compile-time: apply ``direction``

    def __init__(self, dims, origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0), direction=None,
                 dtype=None, device=None):
        dtype = tack.get_default_float() if dtype is None else dtype
        dims = tuple(_integer(d, "an image's size") for d in dims)
        if not 1 <= len(dims) <= 3:
            raise ValueError(f"an image has one to three sizes, not {dims!r}")
        dims += (1,) * (3 - len(dims))
        self.dims = dims
        self.px, self.py = dims[0], dims[1]
        origin, spacing = _three(origin, 0.0, "origin"), _three(spacing, 1.0, "spacing")
        self.ox, self.oy, self.oz = origin
        self.sx, self.sy, self.sz = spacing
        matrix = _EYE3
        if direction is not None:
            matrix = np.eye(3)
            given = np.asarray(direction, float)
            if given.shape == (2, 2):
                matrix[:2, :2] = given
            elif given.size == 9:
                matrix = given.reshape(3, 3)
            else:
                raise ValueError(f"direction is a 3 x 3 matrix, or 2 x 2 for a 2D image, not "
                                 f"{given.shape}")
        if direction is not None and not np.allclose(matrix, np.eye(3)):
            self.ORIENTED = 1
        # Always present, so an f64 grid's scalars are f64 in the kernel; it
        # puts the grid on ``device`` (by default the default device). An image
        # without a direction shares one identity of its type on its device: no
        # kernel writes it, and an AMR hierarchy has an image a box.
        self.direction = (_store(matrix.reshape(-1), dtype, device) if self.ORIENTED
                          else _identity(dtype, device))
        self._origin, self._spacing, self._matrix = origin, spacing, matrix
        _metadata(self, math.prod(dims), 3, dtype)

    @classmethod
    def _assembled(cls, dims, origin, spacing, dtype, device):
        """``UniformCoordinates(dims, origin, spacing, dtype=dtype, device=device)``
        without a direction, its checks or conversions: ``dims`` three Python ints,
        ``origin`` and ``spacing`` three Python floats, ``device`` a `tack.Device`. For the
        thousands of boxes of an AMR hierarchy."""
        out = cls.__new__(cls)
        out.dims = dims
        out.px, out.py = dims[0], dims[1]
        out.ox, out.oy, out.oz = origin
        out.sx, out.sy, out.sz = spacing
        out.direction = _identity(dtype, device)
        out._origin, out._spacing, out._matrix = origin, spacing, _EYE3
        # In the constructor's order (``_metadata``'s): a template's attribute layout
        # is learned per order of names.
        out._size, out._width, out._dtype = dims[0] * dims[1] * dims[2], 3, dtype
        out.length = out._size
        return out

    @property
    def point_dims(self):
        return _point_dims(self.dims)

    @property
    def index_to_world(self):
        """``(origin, steps)`` in f64 on the host: the point at index coordinates
        ``(i, j, k)`` is ``origin + steps @ (i, j, k)``, column ``a`` of ``steps``
        (3 x 3, ``direction`` times ``diag(spacing)``) one step along index axis ``a``."""
        return (np.array(self._origin, float),
                np.asarray(self._matrix, float) @ np.diag(np.asarray(self._spacing, float)))

    def __repr__(self):
        return f"UniformCoordinates of {' x '.join(map(str, self.dims))} points"

    @tack.func
    def get_ijk(self, at):
        x = [at[0] * self.sx, at[1] * self.sy, at[2] * self.sz]
        if self.ORIENTED == 1:
            d = self.direction
            x = [d[0] * x[0] + d[1] * x[1] + d[2] * x[2],
                 d[3] * x[0] + d[4] * x[1] + d[5] * x[2],
                 d[6] * x[0] + d[7] * x[1] + d[8] * x[2]]
        return [self.ox + x[0], self.oy + x[1], self.oz + x[2]]

    @tack.func
    def get(self, p):
        rest = p // self.px
        return self.get_ijk([p - rest * self.px, rest % self.py, rest // self.py])

    def numpy(self):
        k, j, i = np.meshgrid(*(np.arange(n) for n in self.dims[::-1]), indexing="ij")
        ijk = np.stack([i, j, k], axis=-1).reshape(-1, 3) * np.asarray(self._spacing)
        points = np.asarray(self._origin) + ijk @ self._matrix.T
        return points.astype(self.dtype.numpy_dtype)


# ── Arrays of arrays ────────────────────────────────────────────────

@tack.device_class
class Permutation(_Implicit):
    """``base[ids[k]]``: ``base``'s values in the order ``ids`` (integers, explicit or
    not) gives, as VTK's indexed array. Ids of any other kind are refused: with the
    arguments reversed, floats were used as ids and read past the end (#376)."""

    def __init__(self, ids, base):
        self.ids, self.base = _operands(ids, base)
        kind = dtype_of(self.ids).numpy_dtype.kind
        if kind not in "iu" or width_of(self.ids):
            what = (f"vectors of {width_of(self.ids)}" if width_of(self.ids)
                    else f"{dtype_of(self.ids).name} values")
            raise TypeError(f"Permutation(ids, base) takes integer ids first, then the "
                            f"array they index; these ids are {what}")
        _metadata(self, size_of(self.ids), width_of(self.base), dtype_of(self.base))

    @tack.func
    def get(self, k):
        return self.base.get(self.ids.get(k))

    @tack.func
    def __setitem__(self, k, v):
        self.base[self.ids[k]] = v           # a scatter: repeated ids race


@tack.device_class
class _Concatenation(_Implicit):
    def __init__(self, first, second):
        self.first, self.second = first, second
        self.split = size_of(first)
        _metadata(self, size_of(first) + size_of(second), width_of(first), dtype_of(first))

    @tack.func
    def get(self, k):
        return self.first.get(k) if k < self.split else self.second.get(k - self.split)

    @tack.func
    def __setitem__(self, k, v):
        if k < self.split:
            self.first[k] = v
        else:
            self.second[k - self.split] = v


def Concatenate(*arrays):
    """The arrays end to end, as VTK's composite array: of one width and type."""
    if not arrays:
        raise ValueError("Concatenate needs at least one array")
    parts = _operands(*arrays)
    for part in parts[1:]:
        if (width_of(part), dtype_of(part)) != (width_of(parts[0]), dtype_of(parts[0])):
            raise TypeError("concatenated arrays must have one width and one type")
    joined = parts[0]
    for part in parts[1:]:
        joined = _Concatenation(joined, part)
    return joined


@tack.device_class
class Strided(_Implicit):
    """``values[offset + stride * k]`` of a scalar device array, as VTK's strided array:
    one column of interleaved data, or every n-th value."""

    def __init__(self, values, stride, offset=0, size=None):
        values = _operand(values)
        if width_of(values):
            raise TypeError("Strided reads a scalar field; ExtractComponent reads a vector's")
        self.values = values
        self.stride = _integer(stride, "Strided's stride")
        self.offset = _integer(offset, "Strided's offset")
        count = -(-(size_of(values) - self.offset) // self.stride) if size is None else size
        _metadata(self, count, None, dtype_of(values))

    @tack.func
    def get(self, k):
        return self.values[self.offset + self.stride * k]

    @tack.func
    def __setitem__(self, k, v):
        self.values[self.offset + self.stride * k] = v


@tack.device_class
class View(_Implicit):
    """``base[start + k]`` for ``k < size``: a stretch of another array."""

    def __init__(self, base, start, size):
        self.base = _operand(base)
        self.start = _integer(start, "View's start")
        _metadata(self, size, width_of(self.base), dtype_of(self.base))

    @tack.func
    def get(self, k):
        return self.base.get(self.start + k)

    @tack.func
    def __setitem__(self, k, v):
        self.base[self.start + k] = v


@tack.device_class
class ExtractComponent(_Implicit):
    """Component ``c`` of a vector array's values."""

    COMPONENT = 0                             # compile-time: the component read

    def __init__(self, base, component):
        self.base = _operand(base)
        component = _integer(component, "ExtractComponent's component")
        if not width_of(self.base) or not 0 <= component < width_of(self.base):
            raise ValueError(f"component {component} of an array of width "
                             f"{width_of(self.base)}")
        self.COMPONENT = component
        _metadata(self, size_of(self.base), None, dtype_of(self.base))

    @tack.func
    def get(self, k):
        return self.base.get(k)[self.COMPONENT]

    @tack.func
    def __setitem__(self, k, v):
        element = self.base[k]
        element[self.COMPONENT] = v
        self.base[k] = element


@tack.device_class
class _Components2(_Implicit):
    @tack.func
    def get(self, k):
        return [self.c0.get(k), self.c1.get(k)]

    @tack.func
    def __setitem__(self, k, v):
        self.c0[k] = v[0]
        self.c1[k] = v[1]


@tack.device_class
class _Components3(_Implicit):
    @tack.func
    def get(self, k):
        return [self.c0.get(k), self.c1.get(k), self.c2.get(k)]

    @tack.func
    def __setitem__(self, k, v):
        self.c0[k] = v[0]
        self.c1[k] = v[1]
        self.c2[k] = v[2]


@tack.device_class
class _Components4(_Implicit):
    @tack.func
    def get(self, k):
        return [self.c0.get(k), self.c1.get(k), self.c2.get(k), self.c3.get(k)]

    @tack.func
    def __setitem__(self, k, v):
        self.c0[k] = v[0]
        self.c1[k] = v[1]
        self.c2[k] = v[2]
        self.c3[k] = v[3]


def Components(*arrays):
    """Two to four scalar arrays as the components of a vector array, as Viskores'
    composite vector."""
    parts = _operands(*arrays)
    if not 2 <= len(parts) <= 4 or any(width_of(p) for p in parts):
        raise TypeError("Components takes two to four scalar arrays")
    if len({size_of(p) for p in parts}) != 1:
        raise ValueError("the component arrays differ in size")
    if len({dtype_of(p) for p in parts}) != 1:
        raise TypeError("the component arrays differ in type: Cast them to one")
    out = {2: _Components2, 3: _Components3, 4: _Components4}[len(parts)]()
    for c, part in enumerate(parts):
        setattr(out, f"c{c}", part)
    _metadata(out, size_of(parts[0]), len(parts), dtype_of(parts[0]))
    return out


# ── Functions ───────────────────────────────────────────────────────

def _device_function(func):
    if not isinstance(func, Func):
        raise TypeError("the function must be a @tack.func")
    return func


@tack.device_class
class Function(_Implicit):
    """``func(k)`` for ``k < size``: any ``@tack.func`` of the index, as VTK's
    ``vtkStdFunctionArray`` -- but evaluated in the kernel, on every backend. Its
    values are ``dtype`` (and vectors of ``width``) as the function returns them, by
    default the default float type."""

    def __init__(self, func, size, dtype=None, width=None):
        dtype = tack.get_default_float() if dtype is None else dtype
        self.func = _device_function(func)
        _metadata(self, size, width, dtype)

    @tack.func
    def get(self, k):
        return self.func(k)


@tack.device_class
class Transform(_Implicit):
    """``func(base[k])``: another array's values through a ``@tack.func``. ``dtype``
    and ``width`` are the function's results, by default ``base``'s."""

    def __init__(self, func, base, dtype=None, width=None):
        self.func = _device_function(func)
        self.base = _operand(base)
        _metadata(self, size_of(self.base), width if width is not None else width_of(self.base),
                  dtype or dtype_of(self.base))

    @tack.func
    def get(self, k):
        return self.func(self.base.get(k))


@tack.func
def _to_i32(x):
    return tack.i32(x)


@tack.func
def _to_i64(x):
    return tack.i64(x)


@tack.func
def _to_u32(x):
    return tack.u32(x)


@tack.func
def _to_f32(x):
    return tack.f32(x)


@tack.func
def _to_f64(x):
    return tack.f64(x)


@tack.func
def _to_i8(x):
    return tack.i8(x)


@tack.func
def _to_u8(x):
    return tack.u8(x)


@tack.func
def _to_i16(x):
    return tack.i16(x)


@tack.func
def _to_u16(x):
    return tack.u16(x)


@tack.func
def _to_u64(x):
    return tack.u64(x)


_CASTS = {tack.i8: _to_i8, tack.u8: _to_u8, tack.i16: _to_i16, tack.u16: _to_u16,
          tack.i32: _to_i32, tack.u32: _to_u32, tack.i64: _to_i64, tack.u64: _to_u64,
          tack.f32: _to_f32, tack.f64: _to_f64}


def Cast(base, dtype):
    """``base``'s values converted to ``dtype``, component by component."""
    if dtype not in _CASTS:
        raise TypeError(f"Cast converts to {', '.join(t.name for t in _CASTS)}")
    return Transform(_CASTS[dtype], base, dtype=dtype)


@tack.device_class
class RandomUniform(_Implicit):
    """``size`` uniform draws in ``[low, high)``, value ``k`` a pure function of ``k``
    and ``seed`` (``tack.random``: the same on every backend, and from
    ``tack.random.np_uniform`` on the host). Indices repeat past ``2**32``."""

    def __init__(self, size, seed=0, low=0.0, high=1.0):
        self.seed = int(seed)
        self.low, self.span = float(low), float(high) - float(low)
        _metadata(self, size, None, tack.f32)

    @tack.func
    def get(self, k):
        u, _ = random.uniform(random.seed(k, self.seed))
        return self.low + self.span * u


@tack.device_class
class RandomNormal(_Implicit):
    """``size`` normal draws of ``mean`` and ``stddev``, as ``RandomUniform``."""

    def __init__(self, size, seed=0, mean=0.0, stddev=1.0):
        self.seed = int(seed)
        self.mean, self.stddev = float(mean), float(stddev)
        _metadata(self, size, None, tack.f32)

    @tack.func
    def get(self, k):
        z, _ = random.normal(random.seed(k, self.seed))
        return self.mean + self.stddev * z


# ── Any array ───────────────────────────────────────────────────────

def _revision(values):
    """A token that changes whenever Tack may have changed ``values``: a stored
    array's buffer and its write count (`DeviceBuffer.version`), and an
    implicit array's attributes -- its arrays' tokens and its numbers -- so
    something derived from them can tell it is stale. Equal tokens mean
    Tack wrote nothing since; writes through shared memory are not seen."""
    if isinstance(values, _DeviceArray):
        components = getattr(values, "_components", None)
        if components is not None:                     # SOA: its components
            return tuple(_revision(c) for c in components)
        return (id(values._buffer), values._buffer.version)
    if isinstance(values, _Implicit):
        return tuple((name, _revision(value)) for name, value in sorted(vars(values).items()))
    if isinstance(values, (list, tuple)):
        return tuple(_revision(v) for v in values)
    if isinstance(values, (int, float, str, bool, np.generic)) or values is None:
        return values
    return id(values)


def _with_room(array, extra):
    """``array``, new, with its last ``extra`` elements made as room for a caller to
    stage values in after the parts that come before them: `_joined_view` gives
    room only after a buffer marked so, not after one that merely ends where room
    would (an AMR hierarchy's fields end with the finest level's boxes)."""
    if extra:
        array._buffer._room = extra * (getattr(array, "_vector_n", None) or 1)
    return array


def _joined_view(parts, extra=0):
    """``parts`` (stored 1-D arrays of one element type) end to end, and ``extra``
    elements after them, as one view of the memory they are in, where they are
    views of one buffer that abut in order (``array[i:j]``, as an AMR hierarchy's
    boxes are) and, for ``extra``, that buffer was made with that room after them
    (`_with_room`, as ``ghost_cells`` makes it; never another part's); else None.
    Writes through it are writes to the parts."""
    from tack.lang.array import _array_view, view_buffer

    first = parts[0] if parts else None
    root = getattr(getattr(first, "_buffer", None), "_root", None)
    if root is None or not all(type(p) is type(first) and p.layout == "aos"
                               and getattr(p._buffer, "_root", None) is root
                               and p.dtype == first.dtype for p in parts):
        return None
    start = at = first._buffer._start
    for p in parts:
        if p._buffer._start != at:
            return None
        at += p.scalar_size
    width = getattr(first, "_vector_n", None) or 1     # scalars an element
    if extra:
        # The room after them must be made for it, at the buffer's end: a buffer that
        # merely ends where the room would holds other parts' values there.
        capacity = root.nbytes // first.scalar_dtype.numpy_dtype.itemsize
        if getattr(root, "_room", 0) != extra * width or at + extra * width != capacity:
            return None
    count = sum(p.size for p in parts) + extra
    return _array_view(first.dtype, (count,),
                       view_buffer(root, start, at + extra * width - start),
                       all(p._writable for p in parts), first._device)


def _joined(parts):
    """One 1-D array of ``parts`` (stored arrays of one element type, on one
    device) end to end: the stretch of memory they are, without a copy, where
    they are views of one buffer that abut in order (`_joined_view`); else
    ``tack.concat``'s copy."""
    joined = _joined_view(parts)
    return joined if joined is not None else tack.concat(parts)


def size_of(values):
    """The number of values."""
    return values.size


def width_of(values):
    """Components per value: 3 for 3-vectors, None for scalars."""
    if isinstance(values, _Implicit):
        return values.width
    return getattr(values, "_vector_n", None)


def dtype_of(values):
    """The type of each component."""
    return values.scalar_dtype if isinstance(values, _DeviceArray) else values.dtype


def element_type(values):
    """The element type an array of these values stores: ``tack.vec(3, f32)``
    for 3-vectors of f32, the component type for scalars (a stored array's
    ``dtype``)."""
    if isinstance(values, _Implicit):
        return tack.vec(values.width, values.dtype) if values.width else values.dtype
    return values.dtype


def to_host(values):
    """The values as a host array: ``(size,)`` for scalars, ``(size, width)`` for vectors."""
    return values.numpy()


@tack.kernel
def _read_one(values, k, out):
    # Value k of an implicit array, for its host __getitem__.
    for i in range(1):
        out[i] = values[k]


@tack.kernel
def _fill(array, out):
    for k in range(out.shape[0]):
        out[k] = array.get(k)


#: Prototype switch (study/box-set-table): ``materialize`` passes arrays marked
#: ``_READ_IN_PLACE`` (the box set's tables of per-box arrays) through unchanged.
_IN_PLACE = os.environ.get("TACK_TABLES_IN_PLACE", "") == "1"


def materialize(values):
    """``values`` as a device array: itself if it is one, else computed by a kernel."""
    if not isinstance(values, _Implicit):
        return values
    if isinstance(values, _Explicit):
        return values.values
    if _IN_PLACE and getattr(values, "_READ_IN_PLACE", False):
        return values                   # prototype: a table of arrays read where they are
    out = tack.empty((values.size,), element_type(values), device=values._device)
    if values.size:
        _fill(values, out)
    return out
