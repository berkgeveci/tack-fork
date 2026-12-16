# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack: a Python-first compute framework.

Kernels are Python functions decorated with ``@tack.kernel``, compiled when
first called for the device they run on: the CPU (through LLVM), Metal, CUDA,
HIP or Level Zero. Arrays (``tack.empty``, ``tack.array``, ...) hold typed
values on a device, and a kernel runs where its arrays are. ``tack.dataset``,
in the tack-dataset package, adds meshes, fields on them, and the algorithms of
scientific visualization; ``tack.expr``, in the same package, field expressions.
"""

# Enable namespace package merging across tack-core and tack-dataset
from importlib.metadata import PackageNotFoundError as _NotInstalled
from importlib.metadata import version as _installed_version
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
del extend_path

try:
    __version__ = _installed_version("tack-core")
except _NotInstalled:          # a source tree that was never installed
    __version__ = "0+unknown"
del _NotInstalled, _installed_version

from tack._deprecation import TackDeprecationWarning
from tack.lang.array import (
    Array,
    ExportedMemory,
    SoaArray,
    Texture3D,
    arange,
    array,
    array_from_ptr,
    asarray,
    concat,
    copyto,
    empty,
    empty_like,
    from_dlpack,
    full,
    full_like,
    memory_space,
    ones,
    ones_like,
    soa,
    zeros,
    zeros_like,
)
from tack.lang.array_table import ArrayTable
from tack.lang.constant import constant
from tack.lang.device_class import device_class
from tack.lang.func import func
from tack.lang.inspect_kernel import inspect
from tack.lang.inspect_template import inspect_template
from tack.lang.kernel import kernel
from tack.lang.types import (
    ElementType,
    ScalarType,
    f32,
    f64,
    get_default_float,
    i8,
    i16,
    i32,
    i64,
    mat,
    mat2,
    mat3,
    mat4,
    set_default_float,
    u8,
    u16,
    u32,
    u64,
    vec,
    vec2,
    vec3,
    vec4,
)
from tack.runtime.dispatch import (
    Device,
    device,
    device_count,
    get_default_device,
    run_on,
    set_debug,
    set_default_device,
    sync,
    sync_async,
)
from tack.runtime.memory_stats import MemoryInfo, memory_info, memory_peak, reset_peak_memory
from tack.runtime.residency import set_memory_budget


# Shared memory, barrier, thread_id — only usable inside @tack.kernel
def shared(dtype, size):
    """Allocates threadgroup shared memory inside a kernel.

    Parameters
    ----------
    dtype : tack.ScalarType
        Element type of the allocation.
    size : int
        Number of elements, a constant.

    Returns
    -------
    shared array
        An array every thread of the workgroup reads and writes.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("shared() can only be used inside a @tack.kernel")

def shared_like(array, size):
    """Allocates threadgroup shared memory of an array's element type inside a kernel.

    Parameters
    ----------
    array : tack.Array
        Array whose element type the allocation takes.
    size : int
        Number of elements, a constant.

    Returns
    -------
    shared array
        An array every thread of the workgroup reads and writes.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("shared_like() can only be used inside a @tack.kernel")

def select(mask, a, b):
    """Selects ``a`` where ``mask`` is true, else ``b``, component by component.

    Parameters
    ----------
    mask : scalar or vector mask
        A scalar condition, or a comparison vector such as ``v > 0.0``.
    a : scalar or vector
        Value taken where ``mask`` is true; a scalar stands for every component.
    b : scalar or vector
        Value taken where ``mask`` is false; a scalar stands for every component.

    Returns
    -------
    scalar or vector
        The selected value, of the shape of ``mask``, ``a`` or ``b``, whichever
        are vectors (vectors among them have one shape).

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a kernel or device function.
    """
    raise RuntimeError("tack.select() can only be used inside a @tack.kernel")


def barrier():
    """Synchronizes the threads of a workgroup inside a kernel.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("barrier() can only be used inside a @tack.kernel")

def thread_id():
    """Gives the calling thread's index within its workgroup inside a kernel.

    Returns
    -------
    int
        The thread's index, in ``[0, 256)``.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("thread_id() can only be used inside a @tack.kernel")

# Atomic operations — only usable inside @tack.kernel
def atomic_add(array, index, value):
    """Adds ``value`` to ``array[index]`` atomically inside a kernel.

    Parameters
    ----------
    array : tack.Array
        Array holding the target element.
    index : int or tuple of int
        Index of the target element.
    value : int or float
        Value to add, converted to the array's element type.

    Returns
    -------
    int or float
        The element's value before the addition.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("atomic_add() can only be used inside a @tack.kernel")

def atomic_min(array, index, value):
    """Replaces ``array[index]`` by ``min(array[index], value)`` atomically inside a kernel.

    Parameters
    ----------
    array : tack.Array
        Array holding the target element.
    index : int or tuple of int
        Index of the target element.
    value : int or float
        Value to compare, converted to the array's element type.

    Returns
    -------
    int or float
        The element's value before the operation.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("atomic_min() can only be used inside a @tack.kernel")

def atomic_max(array, index, value):
    """Replaces ``array[index]`` by ``max(array[index], value)`` atomically inside a kernel.

    Parameters
    ----------
    array : tack.Array
        Array holding the target element.
    index : int or tuple of int
        Index of the target element.
    value : int or float
        Value to compare, converted to the array's element type.

    Returns
    -------
    int or float
        The element's value before the operation.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("atomic_max() can only be used inside a @tack.kernel")

# ndindex for multi-dimensional parallel iteration
def ndindex(*args):
    """Iterates over a multi-dimensional range in parallel, as ``np.ndindex``.

    A kernel writes ``for i, j in tack.ndindex(w, h)`` as its parallel loop.

    Parameters
    ----------
    *args : int or tuple of (int, int)
        One argument per dimension, slowest first: a size, or a
        ``(start, end)`` pair.

    Returns
    -------
    iterator of tuple of int
        The index of each iteration, one entry per dimension.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("ndindex() can only be used inside a @tack.kernel")


def identity(n):
    """Builds the ``n``-by-``n`` identity matrix inside a kernel, as ``np.identity``.

    Parameters
    ----------
    n : int
        Number of rows and columns, a literal from 1 to 4.

    Returns
    -------
    matrix
        The identity matrix.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("identity() can only be used inside a @tack.kernel")

def block_sum(value):
    """Sums a value across all threads of the workgroup inside a kernel.

    Parameters
    ----------
    value : float
        The calling thread's value.

    Returns
    -------
    float
        The sum over the workgroup, the same on every thread.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("block_sum() can only be used inside a @tack.kernel")

def block_max(value):
    """Finds the greatest of a value across all threads of the workgroup inside a kernel.

    Parameters
    ----------
    value : float
        The calling thread's value.

    Returns
    -------
    float
        The greatest value over the workgroup, the same on every thread.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("block_max() can only be used inside a @tack.kernel")

def block_min(value):
    """Finds the least of a value across all threads of the workgroup inside a kernel.

    Parameters
    ----------
    value : float
        The calling thread's value.

    Returns
    -------
    float
        The least value over the workgroup, the same on every thread.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("block_min() can only be used inside a @tack.kernel")

def local_array(dtype, size):
    """Allocates a per-thread local array inside a kernel.

    ``arr = tack.local_array(tack.f32, 8)`` then reads and writes ``arr[i]``.

    Parameters
    ----------
    dtype : tack.ScalarType
        Element type of the array.
    size : int
        Number of elements, a constant.

    Returns
    -------
    local array
        An array private to the calling thread.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("local_array() can only be used inside a @tack.kernel")

def local_array_like(array, size):
    """Allocates a per-thread local array of an array's element type inside a kernel.

    Parameters
    ----------
    array : tack.Array
        Array whose element type the local array takes.
    size : int
        Number of elements, a constant.

    Returns
    -------
    local array
        An array private to the calling thread.

    Raises
    ------
    RuntimeError
        If called from Python rather than inside a ``@tack.kernel``.
    """
    raise RuntimeError("local_array_like() can only be used inside a @tack.kernel")

def texture3d(source_array, shape=None, interp='linear'):
    """Creates a 3D texture from an array for hardware-accelerated sampling.

    The texture copies the array's data now. Later writes to the array --
    kernel stores, ``from_numpy``, external or DLPack writes -- reach the
    texture only when ``tex.update()`` copies the array again, on every
    backend.

    Parameters
    ----------
    source_array : tack.Array
        An f32 array of ``W * H * D`` elements, x varying fastest.
    shape : tuple of (int, int, int), optional
        The ``(W, H, D)`` dimensions; by default the array's own shape,
        which must then be 3D.
    interp : str, optional
        Interpolation mode (default ``'linear'``, the only one implemented).

    Returns
    -------
    tack.lang.array.Texture3D
        The texture, on the array's device.

    Raises
    ------
    ValueError
        If the shape is not 3D, does not hold the array's elements, the array
        is not f32, or ``interp`` is not ``'linear'``.
    """
    if shape is None:
        shape = source_array.shape
    if len(shape) != 3:
        raise ValueError("texture3d requires a 3D shape")
    return Texture3D(source_array, shape_3d=shape, interp=interp)


#: Public submodules, loaded on first use, so ``import tack`` alone reaches
#: ``tack.arrays.CountingArray``. Those of other packages, by package: ``dataset``,
#: ``interop`` and ``expr`` are tack-dataset's, ``rendering`` tack-rendering's.
_ELSEWHERE = {"dataset": "tack-dataset", "interop": "tack-dataset", "expr": "tack-dataset",
              "rendering": "tack-rendering"}
_SUBMODULES = frozenset({"algorithms", "arrays", "cache", "communication", "math", "random",
                         *_ELSEWHERE})


class _MissingPackage:
    """The last finder on ``sys.meta_path``: asked for ``tack.dataset``,
    ``tack.interop``, ``tack.expr`` or ``tack.rendering`` only once every real
    finder has failed -- their package is not installed -- it raises
    ``ModuleNotFoundError`` saying which package to install. So ``import
    tack.dataset``, ``from tack import dataset`` (through `__getattr__`) and
    ``tack.dataset`` all say it, and with the package installed it is never
    reached. A submodule (``import tack.dataset.views``) imports its parent first,
    which is where it is said. ``importlib.util.find_spec("tack.dataset")``, the
    way to ask whether a package is installed, still gets ``None``
    (`_asked_by_find_spec`)."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        head, _, name = fullname.partition(".")
        if head == __name__ and name in _ELSEWHERE and not _asked_by_find_spec():
            package = _ELSEWHERE[name]
            raise ModuleNotFoundError(f"No module named {fullname!r}: {fullname} is in the "
                                      f"{package} package, which is not installed:\n"
                                      f"    pip install {package}", name=fullname)
        return


def _asked_by_find_spec():
    """Whether ``importlib.util.find_spec`` is asking (a few frames up: it calls the
    import system's ``_find_spec``, which calls the finders), rather than an
    import."""
    import sys

    util = sys.modules.get("importlib.util")
    code = getattr(getattr(util, "find_spec", None), "__code__", None)
    if code is None:
        return False
    frame = sys._getframe(2)
    for _ in range(4):
        if frame is None:
            return False
        if frame.f_code is code:
            return True
        frame = frame.f_back
    return False


def _append_finder():
    import sys

    if _MissingPackage not in sys.meta_path:
        sys.meta_path.append(_MissingPackage)


_append_finder()


def __getattr__(name):
    if name in _SUBMODULES:
        import importlib

        # A package not installed raises ModuleNotFoundError (`_MissingPackage`),
        # not AttributeError, so ``from tack import dataset`` says so: Python
        # turns an AttributeError there into a bare "cannot import name".
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module 'tack' has no attribute {name!r}")


__all__ = [
    "Array",
    "ArrayTable",
    "Device",
    "ElementType",
    "ExportedMemory",
    "MemoryInfo",
    "ScalarType",
    "SoaArray",
    "TackDeprecationWarning",
    "Texture3D",
    "arange",
    "array",
    "array_from_ptr",
    "asarray",
    "atomic_add",
    "atomic_max",
    "atomic_min",
    "barrier",
    "block_max",
    "block_min",
    "block_sum",
    "concat",
    "constant",
    "copyto",
    "device",
    "device_class",
    "device_count",
    "empty",
    "empty_like",
    "f32",
    "f64",
    "from_dlpack",
    "full",
    "full_like",
    "func",
    "get_default_device",
    "get_default_float",
    "i8",
    "i16",
    "i32",
    "i64",
    "identity",
    "inspect",
    "inspect_template",
    "kernel",
    "local_array",
    "local_array_like",
    "mat",
    "mat2",
    "mat3",
    "mat4",
    "memory_info",
    "memory_peak",
    "memory_space",
    "ndindex",
    "ones",
    "ones_like",
    "reset_peak_memory",
    "run_on",
    "select",
    "set_debug",
    "set_default_device",
    "set_default_float",
    "set_memory_budget",
    "shared",
    "shared_like",
    "soa",
    "sync",
    "sync_async",
    "texture3d",
    "thread_id",
    "u8",
    "u16",
    "u32",
    "u64",
    "vec",
    "vec2",
    "vec3",
    "vec4",
    "zeros",
    "zeros_like",
]
