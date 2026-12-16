# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack arrays — typed storage living on a device.

Arrays are made by the NumPy-style constructors (``tack.empty``,
``tack.zeros``, ``tack.array``, ...) and belong to the backend active when
they are made. Moving data between the host and the device is explicit:

    tack.copyto(x, host_values)   # host → device
    host = x.numpy()              # device → host (also np.asarray(x))

On CPU the "device" is just NumPy. On Metal (Apple Silicon unified memory)
transfers copy values into or out of backend storage. On CUDA transfers
can go over PCIe.
"""

import itertools
import math
import os
from dataclasses import dataclass

import numpy as np

try:
    from numpy.lib.array_utils import byte_bounds
except ImportError:  # NumPy 1.x exposes this in its top-level namespace.
    from numpy import byte_bounds

from tack.lang.types import (
    ElementType,
    ScalarType,
    as_dtype,
    f32,
    from_numpy_dtype,
    get_default_float,
    i32,
    i64,
    integer_type_for_range,
    integer_type_for_value,
    mat,
    vec,
)
from tack.runtime import memory_stats, residency


class DeviceBuffer:
    """Defines the interface of a backend's array storage.

    Each backend subclasses it (``NumpyBuffer``, ``MetalBuffer``,
    ``CUDABuffer``, ...); an ``Array`` holds one.
    """

    #: `Backend.name` of whoever allocates this kind of buffer. A class
    #: attribute, so it costs nothing and survives buffers built with
    #: `__new__` (Metal's `wrap_ptr` does that). Only a diagnostic reads
    #: it — see `_arrays_from_another_backend` in lang/kernel.py, which
    #: uses it to explain the AttributeError a backend switch produces.
    backend_name: str = ""

    #: Whether a newly allocated buffer of this kind already holds zeros, so
    #: `tack.zeros` need not fill it. Metal's does (`MetalBuffer`); filling
    #: it anyway waited for every queued launch, a round trip per `zeros`.
    starts_zeroed: bool = False

    #: How many times Tack has written the buffer: counted by every host write
    #: (`Array._check_writable`, which `fill`, `copyto` and uploads call) and by
    #: every kernel launch that may store to it (`check_writable_arrays`), so
    #: something derived from the values (a `CellLocator` from positions) can
    #: tell it is stale. An instance attribute once written; views of one
    #: buffer share it. Writes Tack does not make -- through memory it shares
    #: (DLPack, `export_memory`, `wrap_ptr`) -- are not counted.
    version: int = 0

    #: Whether others may write the storage without Tack: set where it is handed
    #: out (the default `share`, which a DLPack export calls; a CUDA handle
    #: export; `tack.interop.warp`'s sharing) or imported without a copy (the
    #: CPU's `wrap_ptr`, `from_warp`). Such writes change no `version`, so what
    #: is kept by it cannot be (`tack.arrays._outside`, which also takes the GPU
    #: backends' ``_shared``: memory handed out, whose launches complete before
    #: returning). Views read their root's.
    _external_writes: bool = False

    def from_numpy(self, arr: np.ndarray):
        raise NotImplementedError

    def to_numpy(self) -> np.ndarray:
        raise NotImplementedError

    def read_range(self, start: int, count: int) -> np.ndarray:
        """Copies elements ``[start, start + count)`` of the flat storage to the host.

        It serves ``array[i]`` on the host.

        Parameters
        ----------
        start : int
            Index of the first scalar element.
        count : int
            Number of scalar elements.

        Returns
        -------
        numpy.ndarray
            A copy of the range.

        Notes
        -----
        Every shipped buffer overrides it: CPU and Metal slice their
        host-visible views, and CUDA, HIP and Level Zero copy just the range.
        This default copies the whole buffer, which is correct and slow.
        """
        return self.to_numpy().reshape(-1)[start:start + count].copy()

    def fill(self, value):
        raise NotImplementedError

    def fill_bytes(self, pattern: bytes) -> bool:
        """Fills the storage with one element's bytes, repeated.

        Parameters
        ----------
        pattern : bytes
            The bytes of one element.

        Returns
        -------
        bool
            Whether the buffer filled itself; ``False`` tells the caller to upload
            the values instead.

        Notes
        -----
        This default returns ``False``, which suits host-visible storage. CUDA,
        HIP and Level Zero override it to fill on the device
        (``runtime/device_fill.py``).
        """
        return False

    def synchronize(self):
        """Waits for the launches queued on this storage's device.

        A backend that queues launches overrides it; this default does nothing.
        """

    #: Whether `Array.numpy_async` should read this storage in a worker
    #: thread: true where reading waits for queued device work. Storage
    #: whose reads never wait (the CPU's) is read inline.
    waits_off_thread: bool = False

    def thread_binding(self):
        """Makes this storage usable from a thread other than the one that made it.

        ``Array.numpy_async``'s worker enters it; on CUDA it makes the context
        current.

        Returns
        -------
        context manager
            The binding; this default binds nothing.
        """
        import contextlib
        return contextlib.nullcontext()

    def share(self):
        """Hands this storage outside Tack.

        It waits for queued launches, and makes later launches that use the
        storage complete before returning. A backend that queues launches
        overrides it.
        """
        self.synchronize()
        self._external_writes = True

    @property
    def address(self) -> int:
        """Gives the address kernels use, to validate imported atomic storage."""
        raise NotImplementedError

    @property
    def device_address(self) -> int:
        """Gives the address a kernel reads the first element through, as an
        `ArrayTable` records it: `address`, unless the device's kernels see
        memory at another address (Metal's ``gpuAddress``)."""
        return self.address

    @property
    def host_address(self) -> int:
        """Gives the address a CPU kernel reads and writes through.

        Only memory in the host's address space has one; reading it of another
        device's memory raises ``TypeError``, where a CPU kernel bound to device
        pointers would crash.
        """
        raise TypeError(f"a CPU kernel cannot address {self.backend_name or 'device'} memory")

    @property
    def nbytes(self) -> int:
        raise NotImplementedError

    def _view_fields(self, start: int, count: int) -> dict:
        """What a buffer over scalar elements ``[start, start + count)`` of this
        one's storage sets differently from it (`view_buffer`): the shifted
        pointer and the shorter size, in this class's own attributes. A backend
        whose buffers can be viewed overrides it."""
        raise BufferError(f"{self.backend_name or type(self).__name__} arrays have no "
                          f"views; copy the elements instead")


class _View:
    """What a buffer over a stretch of another buffer's storage (`view_buffer`,
    behind ``array[i:j]``) does differently from that buffer, its root.

    Each view is of a subclass of its root's own class (`_view_class`), so
    binding it to a kernel, reading, writing and filling it run the root
    class's code over the view's shifted pointer and size. What concerns the
    allocation rather than the stretch stays with the root: the view frees
    nothing (the root does, once no view holds it), never starts zeroed, and
    shares the root's write count (`DeviceBuffer.version`, so a write through
    any view of an allocation changes the revision of every view of it) and
    its being handed outside Tack (``_shared``: a launch over any part of
    shared memory completes before returning)."""

    starts_zeroed = False
    _owned = False

    @property
    def version(self):
        return self._root.version

    @version.setter
    def version(self, value):
        self._root.version = value

    @property
    def _shared(self):
        return getattr(self._root, "_shared", False)

    @_shared.setter
    def _shared(self, value):
        self._root._shared = value

    @property
    def _external_writes(self):
        return getattr(self._root, "_external_writes", False)

    @_external_writes.setter
    def _external_writes(self, value):
        self._root._external_writes = value

    def export_memory(self):
        raise BufferError("a view has no allocation of its own to export; export the "
                          "array it views, or a copy of this one")

    def __del__(self):
        pass


#: Per root buffer class, its view class (`_view_class`).
_VIEW_CLASSES: dict = {}

#: A root's attributes a view does not take: what `_View` keeps with the root
#: (the write count, being shared, written outside Tack), what frees or recycles the allocation, and
#: values cached for the root's own pointer.
_NOT_VIEWED = frozenset({"version", "_shared", "_external_writes", "_owned", "_pool", "_capacity", "_export_buf",
                         "_address", "_span", "starts_zeroed", "_copies",
                         # what a root that spills keeps (`residency.Resident`)
                         "_ptr", "_spiller", "_spilled", "_host", "_host_version", "_pins",
                         "_used", "_copy"})


def _view_class(root_class):
    cls = _VIEW_CLASSES.get(root_class)
    if cls is None:
        cls = type(f"{root_class.__name__}View", (_View, root_class),
                   {"__module__": root_class.__module__, "__doc__": _View.__doc__})
        _VIEW_CLASSES[root_class] = cls
    return cls


def pointer_view_fields(buffer, start, count, as_pointer=int):
    """`DeviceBuffer._view_fields` for a buffer over a device pointer
    (``_device_ptr``, its ``address`` as an int) with ``_numpy_dtype``,
    ``_shape`` and ``_nbytes``: CUDA's, HIP's and Level Zero's. The pointer is
    kept as ``as_pointer`` makes it, the type the backend's calls take."""
    size = buffer._numpy_dtype.itemsize
    return {"_shape": (count,), "_nbytes": count * size,
            "_device_ptr": as_pointer(buffer.address + start * size)}


def view_buffer(buffer: DeviceBuffer, start: int, count: int) -> DeviceBuffer:
    """A buffer over scalar elements ``[start, start + count)`` of ``buffer``'s
    storage, which it keeps alive. A view of a view is a view of their root."""
    root = getattr(buffer, "_root", buffer)
    start += getattr(buffer, "_start", 0)
    fields = root._view_fields(start, count)
    cls = _view_class(type(root))
    view = object.__new__(cls)
    view.__dict__.update((k, v) for k, v in vars(root).items() if k not in _NOT_VIEWED)
    view.__dict__.update(fields)
    view._root, view._start = root, start
    return view


#: A host copy into a CPU buffer of at least this many bytes runs on several
#: threads (`_host_copy`); a smaller one on the calling thread.
_PARALLEL_COPY_BYTES = 32 << 20
#: Each thread's least share of a parallel copy.
_COPY_CHUNK_BYTES = 8 << 20
#: At most this many threads copy: a few already take what memory gives (jura,
#: 174M ids from i64 into fresh i32 pages: 1 thread 0.33 s, 4 0.09, 8 0.13).
_COPY_THREADS = 8
_copy_pool = None


def _copy_threads():
    import os
    env = os.environ.get("TACK_CPU_THREADS")
    cores = int(env) if env and env.isdigit() and int(env) > 0 else (os.cpu_count() or 1)
    return max(1, min(_COPY_THREADS, cores))


def _reset_copy_pool():
    global _copy_pool
    _copy_pool = None


def _host_copy(dst: np.ndarray, src: np.ndarray):
    """``np.copyto(dst, src)`` -- its ``same_kind`` casting, so a conversion such
    as i64 to i32 happens in the copy -- for arrays of one shape, by up to
    `_COPY_THREADS` threads of their own when it is large (NumPy leaves the GIL
    while it copies). A new CPU buffer's pages are first touched here, so the
    copy also spreads their faults; the buffer's range already has its NUMA
    policy (`_interleave_range`), whichever thread touches it. On jura a 1 GB
    copy into new pages took 0.31 s on one thread and 0.11-0.15 on 4-8. Arrays whose
    memory may overlap take one ``np.copyto``, which reads its source as it was:
    split, a chunk could be written before another thread read it."""
    global _copy_pool
    nbytes = max(dst.nbytes, src.nbytes)
    threads = _copy_threads()
    if (nbytes < _PARALLEL_COPY_BYTES or threads < 2 or dst.shape != src.shape
            or not (dst.flags.c_contiguous and src.flags.c_contiguous)
            or np.may_share_memory(dst, src)):
        np.copyto(dst, src)
        return
    if not np.can_cast(src.dtype, dst.dtype, "same_kind"):
        np.copyto(dst, src)                         # raises as it would
        return
    if _copy_pool is None:
        import os
        from concurrent.futures import ThreadPoolExecutor
        _copy_pool = ThreadPoolExecutor(max_workers=_COPY_THREADS,
                                        thread_name_prefix="tack-copy")
        if hasattr(os, "register_at_fork"):         # POSIX alone: Windows never forks
            os.register_at_fork(after_in_child=_reset_copy_pool)
    d, s = dst.reshape(-1), src.reshape(-1)
    k = int(min(threads, max(1, nbytes // _COPY_CHUNK_BYTES)))
    step = -(-d.size // k)
    for done in [_copy_pool.submit(np.copyto, d[i * step:(i + 1) * step],
                                   s[i * step:(i + 1) * step]) for i in range(k)]:
        done.result()


def _converts_in_copy(buffer, host: np.ndarray, numpy_dtype) -> bool:
    """Whether ``host`` may go into ``buffer`` (of ``numpy_dtype``) unconverted, the
    copy converting it (`_host_copy`): a CPU buffer, and a number type that
    ``same_kind`` casting takes to ``numpy_dtype`` as ``astype`` would."""
    return (type(buffer) is NumpyBuffer and host.dtype.kind in "biuf"
            and np.can_cast(host.dtype, numpy_dtype, "same_kind"))


class NumpyBuffer(DeviceBuffer):
    """CPU backend buffer — just a numpy array, uninitialized when new."""

    backend_name = "cpu"

    def __init__(self, numpy_dtype, shape):
        self._data = np.empty(shape, dtype=numpy_dtype)

    def from_numpy(self, arr: np.ndarray):
        # A reshaped array shares this buffer under another shape; the
        # element count already matches, so copy in the buffer's own shape.
        _host_copy(self._data, arr.reshape(self._data.shape))

    def to_numpy(self) -> np.ndarray:
        return self._data.copy()

    def read_range(self, start: int, count: int) -> np.ndarray:
        return self._data.reshape(-1)[start:start + count].copy()

    def fill(self, value):
        self._data.fill(value)

    def _view_fields(self, start, count):
        return {"_data": self._data.reshape(-1)[start:start + count]}

    @property
    def nbytes(self) -> int:
        return self._data.nbytes

    @property
    def address(self) -> int:
        """The data pointer, computed once per array: NumPy's ``.ctypes``
        builds an object per access, 1.6 µs each, and every CPU dispatch
        binds every array argument."""
        try:
            data, address = self._address
            if data is self._data:
                return address
        except AttributeError:
            pass
        address = self._data.ctypes.data
        self._address = (self._data, address)
        return address

    #: Host memory, so the address is a CPU kernel's (one property, no cost).
    host_address = address

    @property
    def span(self) -> tuple[int, int]:
        """The half-open byte range ``[start, end)`` this buffer occupies.

        Read on every CPU dispatch to decide whether the array arguments
        overlap, so it is computed once per array rather than per call.
        """
        try:
            data, span = self._span
            if data is self._data:
                return span
        except AttributeError:
            pass
        data = self._data
        if data.flags.c_contiguous:
            # `byte_bounds` costs 3 µs; a contiguous array's bounds are its
            # pointer and its size, and the filters make dozens a call.
            start = self.address
            span = (start, start + data.nbytes)
        else:
            span = byte_bounds(data)
        self._span = (data, span)
        return span


@dataclass
class ExportedMemory:
    """Holds a handle for sharing GPU memory across APIs (Tack to Dawn, Vulkan, ...).

    It contains only plain Python values, with no dependency on any GPU
    library. The consumer chooses its import path by ``handle_type``:
    ``backend`` alone does not settle it, since CUDA exports a POSIX fd on
    Linux and a Win32 KMT handle on Windows, which different calls import.
    """
    backend: str            # "metal", "cuda", "hip", "level_zero"
    size: int               # usable data size in bytes
    allocation_size: int    # actual allocation size (may be rounded up)
    handle: object          # backend-specific: MTLBuffer ptr (int), fd (int), etc.
    handle_type: str | None = None    # "mtl_buffer", "posix_fd", "win32_kmt"
    device_uuid: bytes | None = None  # GPU device UUID (CUDA/HIP/L0)


#: What to do about a read-only array, as `Array._check_writable` and
#: `check_writable_arrays` say it: the array came from one of the places it lists.
READ_ONLY_REMEDY = (
    "It was wrapped from memory Tack may not write: by array_from_ptr(), "
    "which takes writable=True if the owner allows writes, from a DLPack "
    "tensor its producer marks read-only, or by a conversion that shares "
    "memory (VTK's copy=False). Make the source writable, or take a copy: "
    "tack.from_dlpack(x, copy=True) (host memory only) or tack.array(x), "
    "or copy=True on the conversion.")

#: What to do about writing an array `Array.on` gave, the one bound for another
#: device's array inside `tack.run_on`: it reads a copy (or the array itself) and
#: is never written.
COPY_REMEDY = (
    "It reads another array's values (Array.on, or an array on another device "
    "inside tack.run_on, read through a copy): write to that array instead, or "
    "give the kernel a writable array on the device it runs on (a.to_device(...)).")


class Array:
    """Holds an n-dimensional array of scalar, vector or matrix elements on a device.

    ``shape`` counts elements and ``dtype`` describes one element, so an
    array of shape ``(n,)`` and dtype ``vec3(f32)`` holds ``3 * n`` scalars
    and downloads as ``(n, 3)``. ``layout`` says how a vector or matrix
    array stores its components: ``"aos"`` interleaves them in one buffer,
    ``"soa"`` keeps one scalar array per component (``SoaArray``); an array
    of scalars says ``"aos"``.

    The constructors (``tack.empty``, ``tack.array``, ``tack.from_dlpack``,
    ...) make arrays; this class is not constructed directly.
    """

    #: How vector or matrix components are stored; see `SoaArray`.
    layout = "aos"

    def __init__(self, dtype: ScalarType, shape: tuple[int, ...], buffer: DeviceBuffer,
                 writable: bool = True, device=None):
        self._dtype = dtype
        self._shape = tuple(shape)
        self._buffer = buffer
        self._writable = writable
        # The backend that made the buffer. Every Tack constructor says; an
        # array built without one takes the default device when asked.
        self._device = device

    @property
    def _backend(self):
        if self._device is None:
            from tack.runtime.dispatch import get_backend
            self._device = get_backend()
        return self._device

    @property
    def device(self):
        """Gives the ``tack.Device`` of this array's memory, where kernels given it run.
        """
        from tack.runtime.dispatch import as_device
        return as_device(self._backend)

    def to_device(self, device) -> 'Array':
        """Gives this array on another device.

        Parameters
        ----------
        device : str or tack.Device
            The device, a ``tack.Device`` or a spec such as ``"cpu"``.

        Returns
        -------
        Array
            This array itself if its memory is usable on ``device``, else a copy
            there, a writable array of its own. A current copy there (`on`) is
            copied on the device, not transferred again.
        """
        from tack.runtime.dispatch import backend_of
        target = backend_of(device)
        if target is self._backend or target.memory_domain == self._backend.memory_domain:
            return self
        current = _current_copy(self, target)
        if current is not None:
            out = empty(self.shape, self.dtype, device=target)
            copyto(out, current)
            return out
        return array(self._host_values(), self.dtype, device=target)

    def on(self, device) -> 'Array':
        """Gives this array's values on another device, read-only.

        Where ``device`` can address the array's memory (its own device, one
        sharing its memory, or the CPU for a Metal array, whose memory is the
        host's), the result reads that memory, without a copy. Elsewhere it reads
        a copy Tack keeps there, made on first use and made again once the array
        has been written since: a copy belongs to the allocation, so a view's is
        its whole array's, and is counted on ``device`` (`tack.memory_info`'s
        ``copies``). After a later write the result's values are unspecified --
        a copy keeps what it copied -- so call ``on`` again after writing.
        Writes Tack does not see (through DLPack or memory it handed out) leave a
        copy stale: `touch` counts one. `tack.run_on` reads arrays on other
        devices this way.

        Parameters
        ----------
        device : str or tack.Device
            The device, a ``tack.Device`` or a spec such as ``"cpu"``.

        Returns
        -------
        Array
            A read-only array of this array's dtype and shape on ``device``: a
            kernel that may store to it is refused.
        """
        from tack.runtime.dispatch import backend_of
        return _on(self, backend_of(device))

    def touch(self):
        """Counts a write Tack did not see.

        A write through memory Tack handed out (DLPack, `export_memory`) or
        wrapped (``wrap_ptr``) changes no write count, so copies of the array
        (`on`) and what was derived from its values (a ``CellLocator``) would be
        kept. After ``touch`` they are made again.
        """
        self._buffer.version += 1

    def _host_values(self) -> np.ndarray:
        """The values as `numpy` gives them, for reading at once: a CPU array's own
        memory rather than a copy of it (a copy from every other device). For a
        copy elsewhere, which copies again: `to_device` of 3 GB on jura took
        0.72 s more in `numpy`'s copy than in the upload."""
        data = getattr(self._buffer, "_data", None)
        if type(self._buffer) is not NumpyBuffer or not isinstance(data, np.ndarray):
            return self.numpy()
        return data if data.shape == self._host_shape else data.reshape(self._host_shape)

    @property
    def scalar_dtype(self):
        """Gives the scalar component type, which backend storage and code generation use."""
        return self._dtype

    @property
    def dtype(self):
        """Gives the type of one element, including its vector or matrix dimensions."""
        n = getattr(self, '_vector_n', None)
        if n is None:
            return self._dtype
        shape = getattr(self, '_matrix_shape', None)
        return _element(self._dtype, shape or (n,))

    @property
    def shape(self):
        """Gives the array's dimensions, without an element's component dimensions."""
        return getattr(self, '_logical_shape', self._shape)

    @property
    def ndim(self) -> int:
        """Gives the number of array dimensions, without an element's components."""
        return len(self.shape)

    @property
    def storage_shape(self):
        """Gives the scalar storage dimensions, with an element's components flattened."""
        return self._shape

    @property
    def scalar_size(self):
        """Gives the number of scalar components in storage."""
        return int(math.prod(self.storage_shape))

    @property
    def nbytes(self) -> int:
        """Gives the bytes of storage the elements occupy."""
        return self.scalar_size * self._dtype.numpy_dtype.itemsize

    @property
    def _starts_zeroed(self) -> bool:
        """Whether new storage holds zeros already, so `zeros` need not fill it."""
        return self._buffer.starts_zeroed

    def _check_writable(self):
        """Refuse a host write to a read-only array; count one to any other (every
        host write calls this first)."""
        if not self._writable:
            raise RuntimeError(f"Array is read-only. {read_only_remedy(self)}")
        self._buffer.version += 1

    def _vector_shape(self):
        """``(*shape, n)`` for a vector array, ``(*shape, rows, columns)`` for a
        matrix array, and None for any other."""
        n = getattr(self, '_vector_n', None)
        if n is None:
            return None
        element = getattr(self, '_matrix_shape', None) or (n,)
        return (*self._logical_shape, *element)

    @property
    def _host_shape(self):
        """The shape of `numpy()`: array dimensions, then element dimensions."""
        return self._vector_shape() or self.shape

    def _upload(self, host: np.ndarray):
        """Copy host values of the right dtype and `_host_shape` to storage."""
        self._check_writable()
        self._buffer.from_numpy(np.ascontiguousarray(host).reshape(self.storage_shape))

    def numpy(self) -> np.ndarray:
        """Copies the values into a new NumPy array.

        Returns
        -------
        numpy.ndarray
            The values, with vector and matrix components as trailing
            dimensions: an array of shape ``(n,)`` and dtype ``vec3(f32)`` gives
            ``(n, 3)``.
        """
        arr = self._buffer.to_numpy()
        # The buffer keeps the shape it was allocated with, so a reshaped
        # view has to impose its own -- the same data either way.
        if arr.shape != self._host_shape:
            arr = arr.reshape(self._host_shape)
        return arr

    def __array__(self, dtype=None, copy=None):
        """``np.asarray(a)``: the values as a NumPy array (always a copy)."""
        if copy is False:
            raise ValueError("a Tack array cannot be viewed by NumPy without a copy")
        arr = self.numpy()
        return arr if dtype is None else arr.astype(dtype, copy=False)

    async def numpy_async(self) -> np.ndarray:
        """Copies the values into a new NumPy array without blocking an ``asyncio`` event loop.

        ``await a.numpy_async()`` gives what ``numpy`` does. The result holds
        every write queued before the call; one queued later by another task may
        or may not be in it.

        Returns
        -------
        numpy.ndarray
            The values, as ``numpy`` gives them.

        Notes
        -----
        Where reading waits for queued launches (CUDA, HIP, Metal, Level Zero),
        the wait and the copy run in a worker thread and the event loop goes on;
        elsewhere it is ``numpy``.
        """
        from tack.runtime.aio import numpy_async
        return await numpy_async(self)

    def fill(self, value):
        """Sets every element to a value.

        Parameters
        ----------
        value : int or float or sequence of them
            A scalar, or for a vector or matrix array one element's components:
            ``colors.fill([1.0, 1.0, 1.0])``.

        Raises
        ------
        RuntimeError
            If the array is read-only.
        TypeError
            If a sequence is given for an array of scalars.
        ValueError
            If the sequence's shape is not an element's.
        """
        self._check_writable()
        if np.ndim(value) == 0:
            if not self._backend.fill_array(self, value):
                self._buffer.fill(value)
            return
        vector_shape = self._vector_shape()
        element = np.asarray(value)
        if vector_shape is None:
            raise TypeError(
                f"fill() takes a scalar for an array of scalars, "
                f"got a value of shape {element.shape}")
        element_shape = vector_shape[len(self._logical_shape):]
        if element.shape != element_shape:
            raise ValueError(
                f"fill() value has shape {element.shape}; "
                f"the elements of this array have shape {element_shape}")
        from tack.runtime.device_fill import element_pattern
        if not self._buffer.fill_bytes(element_pattern(element, self.scalar_dtype.numpy_dtype)):
            self._upload(np.broadcast_to(element.astype(self.scalar_dtype.numpy_dtype),
                                         vector_shape))

    def _reduce(self, op: str):
        """Reduce on the device where that is supported, else via numpy."""
        from tack.runtime.reductions import empty_reduction, reduce_numpy
        if self.size == 0:
            return empty_reduction(op)
        backend = self._backend
        if backend.supports_device_reductions:
            return backend.reduce_array(self._scalar_view(), op)
        return reduce_numpy(self.numpy(), op)

    def sum(self):
        """Sums the array's scalar components.

        Returns
        -------
        float
            The sum; 0.0 for an empty array.

        Notes
        -----
        Parallel floating addition order may vary.
        """
        return self._reduce('sum')

    def min(self):
        """Finds the least scalar component.

        Returns
        -------
        float
            The least value; NaNs propagate, and negative zero wins a tie of
            zeros.

        Raises
        ------
        ValueError
            If the array is empty.
        """
        return self._reduce('min')

    def max(self):
        """Finds the greatest scalar component.

        Returns
        -------
        float
            The greatest value; NaNs propagate, and positive zero wins a tie of
            zeros.

        Raises
        ------
        ValueError
            If the array is empty.
        """
        return self._reduce('max')

    def mean(self):
        """Computes the mean of the scalar components.

        Returns
        -------
        float
            The mean; NaN for an empty array.
        """
        if self.size == 0:
            return float('nan')
        return self.sum() / self.scalar_size

    def export_memory(self) -> ExportedMemory:
        """Exports the array's GPU memory for sharing with another API.

        Returns
        -------
        ExportedMemory
            The backend's tag and a handle another API (Dawn, Vulkan, pycuda)
            imports.

        Raises
        ------
        RuntimeError
            If the backend cannot export memory.

        Notes
        -----
        An array not allocated with ``exportable=True`` is copied once into
        exportable memory.
        """
        if not hasattr(self._buffer, 'export_memory'):
            raise RuntimeError(
                f"Backend {type(self._buffer).__name__} does not support memory export")
        return self._buffer.export_memory()

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """Export this array as a DLPack capsule for zero-copy interop.

        Usage:
            torch_tensor = torch.from_dlpack(tack_array)
            cupy_array = cupy.from_dlpack(tack_array)
            np_array = np.from_dlpack(tack_array)  # numpy 1.25+

        A consumer passing max_version >= (1, 0) gets a versioned capsule,
        which is the only form that can carry the read-only flag. Without
        it the consumer must assume the memory is writable, so NumPy marks
        what it gets read-only and then cannot re-export it -- which breaks
        round trips through anything that hands the array back.
        """
        from tack.lang.dlpack import array_to_dlpack
        if copy is True:
            raise BufferError("Tack DLPack export does not support copy=True")
        versioned = max_version is not None and max_version[0] >= 1
        return array_to_dlpack(self, versioned=versioned)

    def __dlpack_device__(self):
        """Return (device_type, device_id) for the DLPack protocol."""
        from tack.lang.dlpack import dlpack_device
        return dlpack_device(self)

    @property
    def size(self) -> int:
        """Gives the total number of elements in the array."""
        result = 1
        for s in self.shape:
            result *= s
        return result

    def __len__(self) -> int:
        """Number of elements along the first dimension."""
        if not self.shape:
            raise TypeError("len() of a zero-dimensional array")
        return self.shape[0]

    def __getitem__(self, index):
        """Read one element from the host: ``a[i]``, ``a[i, j]``, or ``a[()]`` for a
        zero-dimensional array.

        An array of scalars gives a Python number; a vector or matrix array
        gives a NumPy array of the element. Negative indices count from
        the end, as in Python. This is for inspection and for host-side
        decisions: on backends without host-visible memory each read is a
        transfer of that element, so many elements are read with
        ``numpy()``. Arrays are not written this way; see ``tack.copyto``
        and ``fill``.

        A slice of the first dimension, ``a[i:j]``, is a view: an array of
        those rows over the same storage, as in NumPy (see `_rows`).
        """
        if isinstance(index, slice):
            return self._rows(index)
        shape = self.shape
        indices = index if isinstance(index, tuple) else (index,)
        if len(indices) != len(shape) or not all(
                isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in indices):
            if not shape:
                wanted = "a[()]"
            elif len(shape) == 1:
                wanted = "one integer index"
            else:
                wanted = f"{len(shape)} integer indices"
            raise TypeError(
                f"an array of shape {shape} takes {wanted} on the host, or a[i:j] for a "
                f"view of rows, not {index!r}; to read many elements use numpy()")
        flat = 0
        for i, extent in zip(indices, shape, strict=True):
            i = int(i)
            if not -extent <= i < extent:
                raise IndexError(f"index {index!r} is out of range for an array of shape {shape}")
            flat = flat * extent + (i + extent if i < 0 else i)
        vector_shape = self._vector_shape()
        if vector_shape is None:
            return self._buffer.read_range(flat, 1)[0].item()
        element_shape = vector_shape[len(shape):]
        count = int(math.prod(element_shape))
        return self._buffer.read_range(flat * count, count).reshape(element_shape)

    def __setitem__(self, index, value):
        raise TypeError(
            "arrays are not written by element from the host; build the values in a NumPy "
            "array and call tack.copyto(), use fill(), or write them in a kernel")

    def __iter__(self):
        raise TypeError(
            "an array is not iterated by element from the host; iterate over numpy()")

    def _rows(self, rows: slice) -> 'Array':
        """``a[i:j]``: rows ``i`` to ``j`` of the first dimension as an array over
        the same storage, which it keeps alive. Bounds are as Python's and
        NumPy's (negative from the end, clamped); a step other than 1 is refused,
        since a view is one contiguous stretch. Kernels, copies, reductions and
        DLPack take it as any array; writes through it are writes to this
        array, counted as such (`DeviceBuffer.version`), and it is read-only
        if this array is. An empty range gives a new empty array."""
        shape = self.shape
        if not shape:
            raise TypeError("a zero-dimensional array has no rows to slice")
        start, stop, step = rows.indices(shape[0])
        if step != 1:
            raise ValueError(
                f"a view is one contiguous stretch of rows, so a[i:j] takes no step, not "
                f"{rows.step!r}; tack.arrays.Strided reads every k-th element")
        count = max(stop - start, 0)
        new_shape = (count, *shape[1:])
        if count == 0:
            return empty(new_shape, self.dtype, device=self._backend)
        per_row = int(math.prod(self._host_shape[1:]))
        buffer = view_buffer(self._buffer, start * per_row, count * per_row)
        out = _array_view(self.dtype, new_shape, buffer, self._writable, self._device)
        hold = getattr(self, '_dlpack_hold', None)
        if hold is not None:
            out._dlpack_hold = hold
        return out

    def _row_views(self, offsets) -> list:
        """``[self[offsets[k]:offsets[k + 1]] for k in range(len(offsets) - 1)]``,
        made in one pass: ``offsets`` are row indices, nondecreasing, within the
        first dimension. Each view is what `_rows` makes, but the view class,
        the root's fields and the element layout are worked out once, not per
        view: about 1.5 us a view rather than 9, for what makes thousands of
        pieces of one array (an AMR hierarchy's boxes)."""
        offsets = [int(v) for v in (offsets.tolist() if hasattr(offsets, "tolist")
                                    else offsets)]
        if type(self) is not Array:         # an SoA array slices each component
            return [self[a:b] for a, b in itertools.pairwise(offsets)]
        shape = self.shape
        if not shape:
            raise TypeError("a zero-dimensional array has no rows to slice")
        if offsets and (offsets[0] < 0 or offsets[-1] > shape[0] or
                        any(b < a for a, b in itertools.pairwise(offsets))):
            raise ValueError(f"row offsets are nondecreasing within 0 and {shape[0]}")
        per_row = int(math.prod(self._host_shape[1:]))
        rest = shape[1:]
        dtype, writable, device = self.dtype, self._writable, self._device
        buffer = self._buffer
        root = getattr(buffer, "_root", buffer)
        base = getattr(buffer, "_start", 0)
        cls = _view_class(type(root))
        shared = {k: v for k, v in vars(root).items() if k not in _NOT_VIEWED}
        element = isinstance(dtype, ElementType)
        scalar = dtype.scalar_dtype if element else dtype
        width = dtype.size if element else 1
        matrix = dtype.shape if element and len(dtype.shape) == 2 else None
        hold = getattr(self, '_dlpack_hold', None)
        out = []
        for a, b in itertools.pairwise(offsets):
            count = b - a
            if count == 0:
                out.append(empty((0, *rest), dtype, device=self._backend))
                continue
            start = base + a * per_row
            view = object.__new__(cls)
            fields = view.__dict__
            fields.update(shared)
            fields.update(root._view_fields(start, count * per_row))
            fields["_root"], fields["_start"] = root, start
            array = object.__new__(Array)
            array._dtype, array._buffer = scalar, view
            array._writable, array._device = writable, device
            if element:
                array._shape = (count * per_row,)
                array._vector_n, array._logical_shape = width, (count, *rest)
                if matrix is not None:
                    array._matrix_shape = matrix
            else:
                array._shape = (count, *rest)
            if hold is not None:
                array._dlpack_hold = hold
            out.append(array)
        return out

    def _scalar_view(self):
        """A flat scalar view for storage-level copy, reductions and interop."""
        out = Array(self.scalar_dtype, (self.scalar_size,), self._buffer, self._writable,
                    self._device)
        hold = getattr(self, '_dlpack_hold', None)
        if hold is not None:
            out._dlpack_hold = hold
        return out

    def copy(self) -> 'Array':
        """Copies all values into independent storage on the same device.

        Returns
        -------
        Array
            The copy.
        """
        from tack.algorithms.copy import copy as _copy
        out = empty_like(self)
        _copy(self._scalar_view(), out._scalar_view(), self.scalar_size)
        return out

    def astype(self, dtype) -> 'Array':
        """Copies the array with another component type.

        Parameters
        ----------
        dtype : tack.ScalarType or ElementType
            A scalar type, which changes the component type and keeps the
            element's dimensions, or an element type of the same dimensions.

        Returns
        -------
        Array
            The converted copy.

        Raises
        ------
        TypeError
            If an element type's dimensions differ from the array's elements'.
        """
        dtype = as_dtype(dtype)
        element_shape = self._vector_shape()
        if isinstance(dtype, ElementType):
            if element_shape is None or dtype.shape != element_shape[len(self._logical_shape):]:
                raise TypeError("astype cannot change an element's component dimensions")
        elif element_shape is not None:
            dtype = _element(dtype, self.dtype.shape)
        out = empty(self.shape, dtype, device=self._backend)
        from tack.algorithms.copy import copy as _copy
        _copy(self._scalar_view(), out._scalar_view(), self.scalar_size)
        return out

    def reshape(self, *shape) -> 'Array':
        """Gives the array's storage under a new shape, with the same element type.

        Parameters
        ----------
        *shape : int or tuple of int
            The new shape, as a tuple or as separate integers, as NumPy takes it;
            one dimension may be ``-1``, inferred from the size.

        Returns
        -------
        Array
            An array sharing this one's storage.

        Raises
        ------
        ValueError
            If the new shape holds another number of elements, more than one
            dimension is ``-1``, or a dimension is negative but ``-1``.
        TypeError
            If a dimension is not an integer.
        """
        if len(shape) == 1 and not isinstance(shape[0], (int, np.integer)):
            shape = shape[0]
        new_shape = list(_array_shape(shape, allow_infer=True))
        if new_shape.count(-1) > 1:
            raise ValueError("reshape can infer at most one dimension")
        if -1 in new_shape:
            known = int(math.prod([n for n in new_shape if n != -1]))
            if known == 0 or self.size % known:
                raise ValueError(f"cannot reshape {self.shape} ({self.size} elements) "
                                 f"to {tuple(shape)}")
            new_shape[new_shape.index(-1)] = self.size // known
        new_shape = tuple(new_shape)
        new_size = int(math.prod(new_shape))
        if new_size != self.size:
            raise ValueError(
                f"Cannot reshape {self.shape} ({self.size} elements) "
                f"to {new_shape} ({new_size} elements)")
        reshaped = _array_view(self.dtype, new_shape, self._buffer, self._writable,
                               self._device)
        hold = getattr(self, '_dlpack_hold', None)
        if hold is not None:
            reshaped._dlpack_hold = hold
        return reshaped

    def __repr__(self):
        return f"Array(shape={self.shape}, dtype={self.dtype})"


class SoaArray(Array):
    """Holds a vector or matrix array stored as one scalar array per component.

    ``soa`` makes one from arrays that exist already (from another library,
    through ``from_dlpack`` or ``array_from_ptr``), and a constructor given
    ``layout="soa"`` makes one too. It is an ``Array`` like any other: a
    kernel reads ``a[i]`` as a vector, stores, updates and atomically
    updates it, and only the generated code differs, reading component ``c``
    of element ``i`` from ``a.components[c][i]`` rather than from
    ``i * n + c`` of one buffer. A kernel compiled for one layout is not used
    for the other.

    Notes
    -----
    With no single buffer, an SOA array is not exported whole (DLPack,
    ``export_memory``); its components are.
    """

    layout = "soa"

    def __init__(self, components, element_shape):
        first = components[0]
        super().__init__(first.scalar_dtype, (len(components) * first.size,), None,
                         all(c._writable for c in components), first._backend)
        self._components = tuple(components)
        self._vector_n = len(components)
        self._logical_shape = first.shape
        if len(element_shape) == 2:
            self._matrix_shape = tuple(element_shape)

    @property
    def components(self) -> tuple:
        """Gives the scalar arrays holding each component, in order (row-major for a matrix).

        They are the arrays ``soa`` was given, or the ones a constructor made.
        """
        return self._components

    @property
    def _starts_zeroed(self) -> bool:
        return all(c._starts_zeroed for c in self._components)

    def to_device(self, device) -> 'Array':
        moved = tuple(c.to_device(device) for c in self._components)
        if all(m is c for m, c in zip(moved, self._components)):
            return self
        return SoaArray(moved, self.dtype.shape)

    def on(self, device) -> 'Array':
        return SoaArray(tuple(c.on(device) for c in self._components), self.dtype.shape)

    def touch(self):
        for c in self._components:
            c.touch()

    def _check_writable(self):
        for c in self._components:
            c._check_writable()

    def _upload(self, host: np.ndarray):
        self._check_writable()
        host = np.asarray(host).reshape((*self.shape, self._vector_n))
        for k, c in enumerate(self._components):
            c._upload(host[..., k])

    def numpy(self) -> np.ndarray:
        """Copies the values into a new NumPy array.

        Returns
        -------
        numpy.ndarray
            The values with components as the trailing dimensions, exactly as
            for an interleaved array.
        """
        return np.stack([c.numpy() for c in self._components], axis=-1).reshape(
            self._host_shape)

    async def numpy_async(self) -> np.ndarray:
        import asyncio
        parts = await asyncio.gather(*(c.numpy_async() for c in self._components))
        return np.stack(parts, axis=-1).reshape(self._host_shape)

    def fill(self, value):
        self._check_writable()
        if np.ndim(value) == 0:
            for c in self._components:
                c.fill(value)
            return
        element = np.asarray(value)
        if element.shape != self.dtype.shape:
            raise ValueError(
                f"fill() value has shape {element.shape}; "
                f"the elements of this array have shape {self.dtype.shape}")
        for c, v in zip(self._components, element.reshape(-1), strict=True):
            c.fill(v.item())

    def _reduce(self, op: str):
        from tack.runtime.reductions import empty_reduction, reduce_numpy
        if self.size == 0:
            return empty_reduction(op)
        return reduce_numpy([c._reduce(op) for c in self._components], op)

    def __getitem__(self, index):
        if isinstance(index, slice):
            if not self.shape:
                raise TypeError("a zero-dimensional array has no rows to slice")
            # Each component's rows: a view of each, so the SOA array of them is
            # a view of this one.
            return SoaArray(tuple(c[index] for c in self._components), self.dtype.shape)
        values = [c[index] for c in self._components]
        return np.array(values, dtype=self.scalar_dtype.numpy_dtype).reshape(self.dtype.shape)

    def _scalar_view(self):
        raise TypeError(
            "an SOA array has no single storage to view; its components "
            "(a.components) are separate arrays")

    def copy(self) -> 'Array':
        return SoaArray(tuple(c.copy() for c in self._components), self.dtype.shape)

    def astype(self, dtype) -> 'Array':
        dtype = as_dtype(dtype)
        if isinstance(dtype, ElementType):
            if dtype.shape != self.dtype.shape:
                raise TypeError("astype cannot change an element's component dimensions")
            dtype = dtype.scalar_dtype
        return SoaArray(tuple(c.astype(dtype) for c in self._components), self.dtype.shape)

    def reshape(self, *shape) -> 'Array':
        return SoaArray(tuple(c.reshape(*shape) for c in self._components), self.dtype.shape)

    def _no_single_buffer(self, what):
        return BufferError(
            f"an SOA array has no single buffer for {what}; export its "
            f"components (a.components) one by one, or copy it to one buffer "
            f"with tack.array(a, layout='aos')")

    def export_memory(self) -> ExportedMemory:
        raise self._no_single_buffer("export_memory()")

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        raise self._no_single_buffer("DLPack")

    def __dlpack_device__(self):
        raise self._no_single_buffer("DLPack")

    def __repr__(self):
        return f"Array(shape={self.shape}, dtype={self.dtype}, layout='soa')"


def soa(*components, dtype=None) -> SoaArray:
    """Makes a vector array whose components are the given arrays, without copying.

    ``tack.soa(x, y, z)`` is an array of ``vec3`` elements whose element
    ``i`` is ``(x[i], y[i], z[i])``: the structure-of-arrays layout, for
    data that arrives that way, such as a simulation's coordinate arrays or
    another library's tensors (``from_dlpack``, ``array_from_ptr``). Kernels
    read and write it as they do any vector array, and writes go to the
    component arrays.

    Parameters
    ----------
    *components : Array
        Arrays of scalars of one element type and one shape, on one device.
    dtype : ElementType, optional
        The element type; by default a vector of as many components. A
        matrix type of the same component type makes a matrix array,
        components row-major: ``tack.soa(a, b, c, d, dtype=tack.mat2())``.

    Returns
    -------
    SoaArray
        The array over the components.

    Raises
    ------
    TypeError
        If no components are given, one is not a Tack array of scalars, or
        ``dtype`` does not match the components' number and type.
    ValueError
        If the components differ in type or shape, or are in different
        devices' memory.
    """
    if len(components) == 1 and isinstance(components[0], (list, tuple)):
        components = tuple(components[0])
    if not components:
        raise TypeError("soa() takes the component arrays, at least one")
    for c in components:
        if not isinstance(c, Array):
            raise TypeError(f"soa() takes Tack arrays, not {type(c).__name__}; make one "
                            f"with tack.array(), tack.from_dlpack() or tack.array_from_ptr()")
        if hasattr(c, '_vector_n'):
            raise TypeError(f"soa() takes arrays of scalars, one per component, "
                            f"not an array of {c.dtype}")
    first = components[0]
    for c in components[1:]:
        if c.scalar_dtype is not first.scalar_dtype or c.shape != first.shape:
            raise ValueError(
                f"soa() components must share a dtype and a shape; got {first.dtype} "
                f"{first.shape} and {c.dtype} {c.shape}")
    from tack.runtime.dispatch import same_device
    same_device("soa()", components)
    if dtype is None:
        element = vec(len(components), first.scalar_dtype)
    else:
        element = as_dtype(dtype)
        if not isinstance(element, ElementType) or element.size != len(components):
            raise TypeError(f"soa() was given {len(components)} components; dtype must be "
                            f"a vector or matrix of {len(components)}, not {element}")
        if element.scalar_dtype is not first.scalar_dtype:
            raise TypeError(f"soa() components are {first.scalar_dtype}; dtype {element} "
                            f"has {element.scalar_dtype} components")
    return SoaArray(components, element.shape)


def _check_layout(layout, dtype):
    if layout == "aos":
        return False
    if layout != "soa":
        raise ValueError(f"layout is 'aos' or 'soa', not {layout!r}")
    if not isinstance(dtype, ElementType):
        raise TypeError(f"layout='soa' stores each component of a vector or matrix element "
                        f"in its own array; the dtype {dtype} has no components")
    return True



def _element(scalar, shape):
    """The (cached, so comparable with ``is``) element type of ``shape``."""
    return mat(*shape, scalar) if len(shape) == 2 else vec(shape[0], scalar)


def _array_shape(shape, allow_infer=False):
    import operator
    if isinstance(shape, (int, np.integer)):
        shape = (shape,)
    try:
        dims = tuple(operator.index(n) for n in shape)
    except TypeError as exc:
        raise TypeError("array shape must contain integer dimensions") from exc
    if any(n < 0 and not (allow_infer and n == -1) for n in dims):
        raise ValueError("array dimensions must be nonnegative")
    return dims


def _array_view(dtype, shape, buffer, writable=True, device=None):
    if not isinstance(dtype, (ScalarType, ElementType)):
        raise TypeError("dtype must be a Tack scalar, vector or matrix type")
    scalar = dtype.scalar_dtype if isinstance(dtype, ElementType) else dtype
    storage = (int(math.prod(shape)) * dtype.size,) if isinstance(dtype, ElementType) else shape
    out = Array(scalar, storage, buffer, writable, device)
    if isinstance(dtype, ElementType):
        out._vector_n = dtype.size
        out._logical_shape = shape
        if len(dtype.shape) == 2:
            out._matrix_shape = dtype.shape
    return out


def read_only_remedy(array) -> str:
    """What to do about writing the read-only ``array``: `COPY_REMEDY` for one
    `Array.on` gave, else `READ_ONLY_REMEDY`."""
    return COPY_REMEDY if getattr(array, "_reads", False) else READ_ONLY_REMEDY


def _addresses(target, home) -> bool:
    return target is home or target.memory_domain == home.memory_domain


def _on(source, target):
    """`Array.on`: a read-only array on ``target`` over ``source``'s memory or a
    current copy of it. The array made is kept on ``source`` per memory domain
    and given again while it is current, so a launch that reads it every call
    (`tack.run_on`) finds its call signature cached."""
    home = source._backend
    made = source.__dict__.get("_on_arrays")
    if made is None:
        made = source._on_arrays = {}
    buffer = source._buffer
    root = getattr(buffer, "_root", buffer)
    key = target.memory_domain
    kept = made.get(key)
    if _addresses(target, home):
        if kept is None:
            kept = made[key] = (None, _reading(source, buffer, home))
        return kept[1]
    if home.name == "metal" and target.name == "cpu":
        # Unified memory: the CPU reads the Metal buffer's own memory, once the
        # launches that may write it are done (the device-memory plan's D4).
        buffer.synchronize()
        if kept is None:
            alias = NumpyBuffer.__new__(NumpyBuffer)
            alias._data = buffer._view
            alias._home = buffer                # the Metal memory lives while this does
            kept = made[key] = (None, _reading(source, alias, target))
        return kept[1]
    copy = _copy_of(root, target)
    if kept is not None and kept[0] is copy:
        return kept[1]
    start = getattr(buffer, "_start", 0)
    count = source.scalar_size
    over = copy if start == 0 and count * source._dtype.numpy_dtype.itemsize == copy.nbytes \
        else view_buffer(copy, start, count)
    made[key] = (copy, _reading(source, over, target))
    return made[key][1]


def _reading(source, buffer, device):
    """A read-only array of ``source``'s dtype and shape over ``buffer`` on
    ``device``, marked as reading another array (`read_only_remedy`)."""
    out = _array_view(source.dtype, source.shape, buffer, writable=False, device=device)
    out._reads = True
    return out


def _copy_of(root, target):
    """``root``'s copy on ``target``, current with the root's revision: the one it
    keeps (``root._copies``, by memory domain), or one made now, counted on
    ``target`` as a copy. A stale copy is replaced, not overwritten, so arrays
    still holding it keep their values."""
    table = root.__dict__.get("_copies")
    if table is None:
        table = root._copies = {}
    version = root.version
    kept = table.get(target.memory_domain)
    if kept is not None and kept[1] == version:
        return kept[0]
    host = np.ascontiguousarray(root.to_numpy()).reshape(-1)
    copy = _allocate(target, from_numpy_dtype(host.dtype), (host.size,), copy=True)
    copy.from_numpy(host)
    table[target.memory_domain] = (copy, version)
    return copy


def _current_copy(source, target):
    """A read-only array over ``source``'s current copy on ``target``, if its
    allocation keeps one; else None (none is made)."""
    buffer = source._buffer
    root = getattr(buffer, "_root", buffer)
    kept = (root.__dict__.get("_copies") or {}).get(target.memory_domain)
    if kept is None or kept[1] != root.version:
        return None
    return _on(source, target)


def _host_dtype(host: np.ndarray, values) -> ScalarType:
    """The dtype an array made from host ``values`` gets when none is given.

    A NumPy array keeps its own. Python numbers and sequences of them, which
    NumPy would make float64 or int64, become the default float type (f32
    unless `set_default_float` changed it; f64 is not available on every
    backend), and i32 unless a value needs i64.
    """
    if isinstance(values, np.ndarray) or isinstance(values, np.generic):
        return from_numpy_dtype(host.dtype)
    if host.dtype.kind == 'f':
        return get_default_float()
    if host.dtype.kind in 'iu':
        if host.size == 0:
            return i32
        low, high = int(host.min()), int(host.max())
        return i32 if integer_type_for_value(low) is i32 and integer_type_for_value(high) is i32 \
            else from_numpy_dtype(host.dtype)
    if host.dtype.kind == 'b':
        raise TypeError("Tack has no boolean arrays; pass dtype=tack.u8 or tack.i32")
    return from_numpy_dtype(host.dtype)


def _target(device):
    """The backend ``device`` names: a `Device`, a spec, a backend, or None for
    the default device."""
    from tack.runtime.backend import Backend
    from tack.runtime.dispatch import backend_of
    return device if isinstance(device, Backend) else backend_of(device)


def empty(shape, dtype=None, *, device=None, exportable=False, layout="aos") -> Array:
    """Makes a new array of uninitialized scalar, vector or matrix elements.

    A vector array of shape ``(n,)`` and dtype ``vec3(f32)`` downloads as
    ``(n, 3)``. Initialize its values with a kernel, ``fill`` or
    ``tack.copyto`` before reading.

    Parameters
    ----------
    shape : int or tuple of int
        The array's dimensions, counting elements.
    dtype : tack.ScalarType or ElementType or numpy.dtype, optional
        Type of one element, a Tack type or anything NumPy reads as a dtype
        (``np.float32``, ``"int64"``); by default the default float type (f32
        unless ``set_default_float`` changed it).
    device : str or tack.Device, optional
        Device of the array, a ``tack.Device`` or a spec such as ``"cuda"``;
        by default the default device.
    exportable : bool, optional
        Whether to allocate memory ``export_memory`` can hand out without a
        copy (default ``False``).
    layout : str, optional
        ``"aos"`` (default) to interleave a vector or matrix array's
        components, ``"soa"`` to store them one array each (see ``SoaArray``).

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the shape is not integers, the element type has no Tack
        counterpart (``float16``) or the device does not support it, or
        ``layout`` is ``"soa"`` with a scalar type.
    ValueError
        If a dimension is negative, ``layout`` is unknown, or ``device`` is
        not a device.

    Notes
    -----
    No backend clears a new array. ``TACK_FILL_NEW=0xFF`` (or debug mode)
    fills every one with that byte, so a read before a write shows as NaN,
    -1 in a signed integer or the largest value of an unsigned one.
    """
    backend = _target(device)
    shape = _array_shape(shape)
    dtype = get_default_float() if dtype is None else as_dtype(dtype)
    if _check_layout(layout, dtype):
        return SoaArray(tuple(empty(shape, dtype.scalar_dtype, device=backend,
                                    exportable=exportable) for _ in range(dtype.size)),
                        dtype.shape)
    scalar = dtype.scalar_dtype if isinstance(dtype, ElementType) else dtype
    _check_dtype(backend, scalar)
    storage = (int(math.prod(shape)) * dtype.size,) if isinstance(dtype, ElementType) else shape
    buffer = _allocate(backend, scalar, storage, exportable=exportable)
    return _array_view(dtype, shape, buffer, device=backend)


def _check_dtype(backend, scalar):
    """Refuse an array of a type the device's kernels cannot take (``f64`` on
    Metal, or on a Level Zero device without it) where it is made, rather than
    at the first kernel that is given it."""
    if scalar not in backend.supported_dtypes:
        supported = ", ".join(str(t) for t in sorted(backend.supported_dtypes,
                                                     key=lambda t: t.name))
        raise TypeError(
            f"{scalar} arrays are not supported on {backend.label}, whose kernels "
            f"take {supported}. Use a supported type (f32 for f64), or keep the "
            f"array on a device that has {scalar}."
            + (f" {scalar} is the default float type: tack.set_default_float(tack.f32) "
               f"makes arrays f32 by default." if scalar is get_default_float()
               and scalar is not f32 else ""))


def _allocate(backend, dtype, shape, copy=False, **options):
    """``backend.allocate_array``, with room made for it (`residency.allocate`):
    on a device out of memory (``DeviceMemoryError``; NumPy's ``MemoryError`` on
    the CPU) it collects Python's garbage and tries once more, and on a device
    that spills (CUDA, HIP, Level Zero, not integrated) it then spills arrays to
    host memory until the allocation succeeds or nothing is left to spill; with
    a budget (`tack.set_memory_budget`) it spills before the allocation would
    pass it. A dropped array in a reference cycle -- a topology's cached locator
    holds a dataset of it -- keeps its memory until the cycle collector runs,
    and that collector counts objects, not device memory: a 16 GB GPU ran out
    with dropped meshes still on it. The buffer is counted on its device
    (`tack.runtime.memory_stats`), and one the device may spill is registered
    (`residency.register`; not exportable memory, which is handed out)."""
    buffer = failed = None
    if not memory_stats.budgets or memory_stats._count_of(backend).budget is None:
        try:
            buffer = backend.allocate_array(dtype, shape, **options)
        except MemoryError:
            failed = True
    if buffer is None:
        nbytes = int(math.prod(shape)) * dtype.numpy_dtype.itemsize
        buffer = residency.allocate(backend, nbytes,
                                    lambda: backend.allocate_array(dtype, shape, **options),
                                    failed)
    memory_stats.counted(backend, buffer, copy)
    if backend.spills and not options.get("exportable"):
        residency.register(backend, buffer, copy)
    return _filled_new(buffer, dtype)


#: ``TACK_FILL_NEW=off``: no fill, debug mode's included (unset leaves debug mode's).
_FILL_OFF = "off"


def _fill_setting(text):
    """``TACK_FILL_NEW``'s byte: ``None`` unset or empty, `_FILL_OFF` for ``off``,
    else an integer from 0 to 255 in Python's spelling (``0xFF``, ``255``)."""
    text = (text or "").strip().lower()
    if text == "":
        return None
    if text == "off":
        return _FILL_OFF
    try:
        byte = int(text, 0)
    except ValueError:
        byte = -1
    if not 0 <= byte <= 255:
        raise ValueError(f"TACK_FILL_NEW is a byte (0xFF, 255) or off, not {text!r}")
    return byte


#: The byte every new array is filled with, `_FILL_OFF`, or ``None``:
#: ``TACK_FILL_NEW``, read when Tack is imported. Debug mode fills with 0xFF when
#: this is unset (``None``), not when it is ``off``.
_FILL_NEW = _fill_setting(os.environ.get("TACK_FILL_NEW"))


def _new_fill():
    """The byte new arrays are filled with now, or ``None``: ``TACK_FILL_NEW``'s, none
    for ``off``, else 0xFF in debug mode (`tack.set_debug`)."""
    if _FILL_NEW == _FILL_OFF:
        return None
    if _FILL_NEW is not None:
        return _FILL_NEW
    from tack.runtime import dispatch

    return 0xFF if dispatch._debug else None


def _filled_new(buffer, dtype):
    """``buffer``, filled with `_new_fill`'s byte when there is one. A new array's
    contents are unspecified on every backend, and no backend clears them, so code
    that reads an array before writing it reads what the allocator left, zeros as
    often as not; filled with 0xFF it reads NaN, -1 (signed) or the type's largest
    value (unsigned) instead, on every backend alike. On the device where the
    buffer fills itself (``fill_bytes``: CUDA, HIP, Level Zero), through its
    storage elsewhere."""
    byte = _new_fill()
    if byte is None or buffer.nbytes == 0:
        return buffer
    pattern = bytes([byte]) * np.dtype(dtype.numpy_dtype).itemsize
    if not buffer.fill_bytes(pattern):
        buffer.fill(np.frombuffer(pattern, dtype.numpy_dtype)[0])
    if buffer.starts_zeroed and byte:
        buffer.starts_zeroed = False                # Metal's fresh buffers, filled
    return buffer


def _empty_for_mpi(shape, dtype, device) -> Array:
    """``empty``, in memory a GPU-aware MPI reads and writes directly
    (``Backend.allocate_mpi_array``): what ``tack.communication`` receives
    into, and copies an array it cannot hand to MPI as it is into."""
    backend = _target(device)
    shape = _array_shape(shape)
    dtype = as_dtype(dtype)
    scalar = dtype.scalar_dtype if isinstance(dtype, ElementType) else dtype
    _check_dtype(backend, scalar)
    storage = (int(math.prod(shape)) * dtype.size,) if isinstance(dtype, ElementType) else shape
    buffer = _filled_new(memory_stats.counted(backend, backend.allocate_mpi_array(scalar,
                                                                                 storage)),
                         scalar)
    return _array_view(dtype, shape, buffer, device=backend)


def zeros(shape, dtype=None, *, device=None, layout="aos") -> Array:
    """Makes a new array of zeros, filled on the device.

    Parameters
    ----------
    shape : int or tuple of int
        The array's dimensions, counting elements.
    dtype : tack.ScalarType or ElementType or numpy.dtype, optional
        Type of one element, a Tack type or anything NumPy reads as a dtype
        (``np.float32``, ``"int64"``); by default the default float type (f32
        unless ``set_default_float`` changed it).
    device : str or tack.Device, optional
        Device of the array, a ``tack.Device`` or a spec such as ``"cuda"``;
        by default the default device.
    layout : str, optional
        ``"aos"`` (default) to interleave a vector or matrix array's
        components, ``"soa"`` to store them one array each (see ``SoaArray``).

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the shape is not integers, the element type has no Tack
        counterpart (``float16``) or the device does not support it, or
        ``layout`` is ``"soa"`` with a scalar type.
    ValueError
        If a dimension is negative, ``layout`` is unknown, or ``device`` is
        not a device.
    """
    a = empty(shape, dtype, device=device, layout=layout)
    if not a._starts_zeroed:
        a.fill(0)
    return a


def ones(shape, dtype=None, *, device=None, layout="aos") -> Array:
    """Makes a new array of ones.

    Parameters
    ----------
    shape : int or tuple of int
        The array's dimensions, counting elements.
    dtype : tack.ScalarType or ElementType or numpy.dtype, optional
        Type of one element, a Tack type or anything NumPy reads as a dtype
        (``np.float32``, ``"int64"``); by default the default float type (f32
        unless ``set_default_float`` changed it).
    device : str or tack.Device, optional
        Device of the array, a ``tack.Device`` or a spec such as ``"cuda"``;
        by default the default device.
    layout : str, optional
        ``"aos"`` (default) to interleave a vector or matrix array's
        components, ``"soa"`` to store them one array each (see ``SoaArray``).

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the shape is not integers, the element type has no Tack
        counterpart (``float16``) or the device does not support it, or
        ``layout`` is ``"soa"`` with a scalar type.
    ValueError
        If a dimension is negative, ``layout`` is unknown, or ``device`` is
        not a device.
    """
    a = empty(shape, dtype, device=device, layout=layout)
    a.fill(1)
    return a


def full(shape, fill_value, dtype=None, *, device=None, layout="aos") -> Array:
    """Makes a new array with every element set to one value.

    Parameters
    ----------
    shape : int or tuple of int
        The array's dimensions, counting elements.
    fill_value : int or float or sequence of them
        The value; a sequence fills vector or matrix elements and needs an
        element ``dtype``.
    dtype : tack.ScalarType or ElementType or numpy.dtype, optional
        Type of one element, a Tack type or anything NumPy reads as a dtype
        (``np.float32``, ``"int64"``); by default the default float type for a
        Python float (f32 unless ``set_default_float`` changed it), and i32
        for an int (i64 if it needs it).
    device : str or tack.Device, optional
        Device of the array, a ``tack.Device`` or a spec such as ``"cuda"``;
        by default the default device.
    layout : str, optional
        ``"aos"`` (default) to interleave a vector or matrix array's
        components, ``"soa"`` to store them one array each (see ``SoaArray``).

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the shape is not integers, the element type has no Tack
        counterpart (``float16``) or the device does not support it, or
        ``layout`` is ``"soa"`` with a scalar type.
    ValueError
        If a dimension is negative, ``layout`` is unknown, or ``device`` is
        not a device.
    """
    if dtype is None:
        dtype = _host_dtype(np.asarray(fill_value), fill_value)
    a = empty(shape, dtype, device=device, layout=layout)
    a.fill(fill_value)
    return a


def _like(prototype, dtype, device, layout):
    if not isinstance(prototype, (Array, np.ndarray)):
        raise TypeError("expected a Tack array or NumPy array as the prototype")
    if dtype is None:
        dtype = prototype.dtype if isinstance(prototype, Array) \
            else from_numpy_dtype(prototype.dtype)
    else:
        dtype = as_dtype(dtype)
        if (isinstance(dtype, ScalarType) and isinstance(prototype, Array)
                and isinstance(prototype.dtype, ElementType)):
            dtype = _element(dtype, prototype.dtype.shape)
    if device is None and isinstance(prototype, Array):
        device = prototype._backend
    if layout is None:
        layout = prototype.layout if isinstance(prototype, Array) else "aos"
        if not isinstance(dtype, ElementType):
            layout = "aos"
    return empty(prototype.shape, dtype, device=device, layout=layout)


def empty_like(prototype, dtype=None, *, device=None, layout=None) -> Array:
    """Makes a new uninitialized array of a prototype's shape and element type.

    Parameters
    ----------
    prototype : tack.Array or numpy.ndarray
        Array whose shape and element type the new one takes; nothing is read
        from it.
    dtype : tack.ScalarType or ElementType, optional
        Type of one element; by default the prototype's. A scalar type changes
        the component type of a vector or matrix prototype and keeps its
        element dimensions.
    device : str or tack.Device, optional
        Device of the array; by default a Tack prototype's, else the default
        device.
    layout : str, optional
        ``"aos"`` or ``"soa"``; by default a Tack prototype's, else ``"aos"``.

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the prototype is neither a Tack nor a NumPy array.
    """
    return _like(prototype, dtype, device, layout)


def zeros_like(prototype, dtype=None, *, device=None, layout=None) -> Array:
    """Makes a new array of zeros of a prototype's shape and element type.

    Parameters
    ----------
    prototype : tack.Array or numpy.ndarray
        Array whose shape and element type the new one takes; nothing is read
        from it.
    dtype : tack.ScalarType or ElementType, optional
        Type of one element; by default the prototype's. A scalar type changes
        the component type of a vector or matrix prototype and keeps its
        element dimensions.
    device : str or tack.Device, optional
        Device of the array; by default a Tack prototype's, else the default
        device.
    layout : str, optional
        ``"aos"`` or ``"soa"``; by default a Tack prototype's, else ``"aos"``.

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the prototype is neither a Tack nor a NumPy array.
    """
    a = _like(prototype, dtype, device, layout)
    if not a._starts_zeroed:
        a.fill(0)
    return a


def ones_like(prototype, dtype=None, *, device=None, layout=None) -> Array:
    """Makes a new array of ones of a prototype's shape and element type.

    Parameters
    ----------
    prototype : tack.Array or numpy.ndarray
        Array whose shape and element type the new one takes; nothing is read
        from it.
    dtype : tack.ScalarType or ElementType, optional
        Type of one element; by default the prototype's. A scalar type changes
        the component type of a vector or matrix prototype and keeps its
        element dimensions.
    device : str or tack.Device, optional
        Device of the array; by default a Tack prototype's, else the default
        device.
    layout : str, optional
        ``"aos"`` or ``"soa"``; by default a Tack prototype's, else ``"aos"``.

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the prototype is neither a Tack nor a NumPy array.
    """
    a = _like(prototype, dtype, device, layout)
    a.fill(1)
    return a


def full_like(prototype, fill_value, dtype=None, *, device=None, layout=None) -> Array:
    """Makes a new array of a prototype's shape and element type, every element set to one value.

    Parameters
    ----------
    prototype : tack.Array or numpy.ndarray
        Array whose shape and element type the new one takes; nothing is read
        from it.
    fill_value : int or float or sequence of them
        The value; a sequence fills vector or matrix elements.
    dtype : tack.ScalarType or ElementType, optional
        Type of one element; by default the prototype's. A scalar type changes
        the component type of a vector or matrix prototype and keeps its
        element dimensions.
    device : str or tack.Device, optional
        Device of the array; by default a Tack prototype's, else the default
        device.
    layout : str, optional
        ``"aos"`` or ``"soa"``; by default a Tack prototype's, else ``"aos"``.

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    TypeError
        If the prototype is neither a Tack nor a NumPy array.
    """
    a = _like(prototype, dtype, device, layout)
    a.fill(fill_value)
    return a


def array(obj, dtype=None, *, device=None, layout=None) -> Array:
    """Makes a new array holding a copy of some data.

    Parameters
    ----------
    obj : numpy.ndarray or sequence or Array
        The data: a NumPy array, a (nested) sequence, or a Tack array.
    dtype : tack.ScalarType or ElementType, optional
        Type of one element. Without it, all of ``obj``'s dimensions are
        array dimensions, a NumPy array keeps its type, and Python floats and
        ints become the default float type (f32 unless ``set_default_float``
        changed it) and i32 (i64 if a value needs it). With an element type
        such as ``vec3(f32)``, the trailing dimensions are the elements'
        components.
    device : str or tack.Device, optional
        Device of the array; by default a Tack array's own, else the default
        device.
    layout : str, optional
        ``"aos"`` or ``"soa"`` for a vector or matrix array (see
        ``SoaArray``); by default a Tack array keeps its own and other data is
        interleaved.

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    ValueError
        If the data's trailing dimensions are not the element type's.
    TypeError
        If the data is boolean or of a type Tack has no counterpart for.
    """
    if isinstance(obj, Array):
        if layout is not None and layout != obj.layout:
            if device is not None:
                obj = obj.to_device(device)
            out = empty(obj.shape, obj.dtype if dtype is None else dtype,
                        device=obj._backend, layout=layout)
            copyto(out, obj)
            return out
        if device is not None and _target(device).memory_domain != obj._backend.memory_domain:
            moved = obj.to_device(device)
            return moved if dtype is None else moved.astype(dtype)
        return obj.copy() if dtype is None else obj.astype(dtype)
    host = np.asarray(obj)
    dtype = _host_dtype(host, obj) if dtype is None else as_dtype(dtype)
    shape = host.shape
    if isinstance(dtype, ElementType):
        rank = len(dtype.shape)
        if len(shape) < rank or shape[-rank:] != dtype.shape:
            raise ValueError(f"input shape {shape} must end with element shape {dtype.shape}")
        shape = shape[:-rank]
    out = empty(shape, dtype, device=device, layout=layout or "aos")
    target = out.scalar_dtype.numpy_dtype
    # Into the CPU's memory a conversion happens in the copy (`_host_copy`).
    if not _converts_in_copy(out._buffer, host, target):
        host = host.astype(target, copy=False)
    out._upload(host)
    return out


def asarray(obj, dtype=None, *, device=None, layout=None) -> Array:
    """Gives some data as a Tack array, copying only when it must.

    Parameters
    ----------
    obj : numpy.ndarray or sequence or Array
        The data.
    dtype : tack.ScalarType or ElementType, optional
        Type of one element; by default any.
    device : str or tack.Device, optional
        Device of the array; by default any.
    layout : str, optional
        ``"aos"`` or ``"soa"``; by default either.

    Returns
    -------
    Array
        ``obj`` itself if it is a Tack array of ``dtype`` on ``device`` in
        ``layout``, else ``array(obj, dtype, device=device, layout=layout)``.
    """
    if isinstance(obj, Array):
        if layout is not None and layout != obj.layout:
            return array(obj, dtype, device=device, layout=layout)
        if device is not None:
            obj = obj.to_device(device)
        if dtype is None or as_dtype(dtype) == obj.dtype:
            return obj
        return obj.astype(dtype)
    return array(obj, dtype, device=device, layout=layout)


def _storage(array):
    """``[(root buffer, first scalar, scalars)]``: the storage ``array`` occupies,
    one entry per buffer (an SOA array's components'). A view's is a stretch of
    its root's."""
    arrays = array.components if isinstance(array, SoaArray) else (array,)
    out = []
    for a in arrays:
        buffer = a._buffer
        out.append((getattr(buffer, "_root", buffer), getattr(buffer, "_start", 0),
                    a.scalar_size))
    return out


def _partly_overlap(a, b):
    """Whether arrays ``a`` and ``b`` share storage other than element for element:
    stretches of one root that overlap without starting at the same scalar."""
    for root, start, count in _storage(a):
        for other, other_start, other_count in _storage(b):
            if (root is other and start != other_start
                    and start < other_start + other_count and other_start < start + count):
                return True
    return False


def copyto(dst: Array, src):
    """Copies data into an existing array, as ``np.copyto`` does.

    ``copyto`` only writes into Tack arrays: ``numpy`` reads one into a new
    NumPy array, and ``np.copyto`` copies between NumPy arrays.

    Parameters
    ----------
    dst : Array
        The array to write.
    src : numpy.ndarray or sequence or int or float or Array
        Host data whose shape is ``dst.numpy()``'s or broadcasts to it,
        converted to ``dst``'s type; or a Tack array of ``dst``'s shape on
        ``dst``'s device (``src.to_device(dst.device)`` brings one from
        another device).

    Raises
    ------
    TypeError
        If ``dst`` is not a Tack array.
    ValueError
        If a Tack ``src`` differs from ``dst`` in shape or in the number of
        components an element has (component types are converted), or is in
        another device's memory, or host data does not broadcast to
        ``dst``'s values.
    RuntimeError
        If ``dst`` is read-only.

    Notes
    -----
    ``src`` and ``dst`` may overlap -- two views of one array's rows, say
    ``copyto(a[1:], a[:-1])`` -- and the result is as if ``src`` were read
    whole first, as NumPy's: a source over part of the destination's
    storage is copied to new storage before it is written.
    """
    if not isinstance(dst, Array):
        raise TypeError(f"copyto() writes into a Tack array, not {type(dst).__name__}")
    if isinstance(src, Array):
        if src.shape != dst.shape or src.scalar_size != dst.scalar_size:
            raise ValueError(f"copyto() from an array of shape {src.shape} and dtype "
                             f"{src.dtype} into one of shape {dst.shape} and dtype {dst.dtype}")
        from tack.runtime.dispatch import same_device
        same_device("copyto()", (dst, src))
        dst._check_writable()
        if _partly_overlap(dst, src):
            # The copy runs element by element, in no order: an element written
            # before another reads it would be read already overwritten.
            src = src.copy()
        from tack.algorithms.copy import copy as _copy
        if src.layout == dst.layout == "aos":
            _copy(src._scalar_view(), dst._scalar_view(), dst.scalar_size)
            return
        # An SOA array has no one buffer: copy element by element, which
        # reads and writes either layout.
        if getattr(src.dtype, 'shape', None) != getattr(dst.dtype, 'shape', None):
            raise ValueError(f"copyto() from an array of {src.dtype} elements into one "
                             f"of {dst.dtype} elements")
        _copy(src.reshape(src.size), dst.reshape(dst.size), dst.size)
        return
    target = dst.scalar_dtype.numpy_dtype
    # Into the CPU's memory a NumPy array's conversion happens in the copy
    # (`_host_copy`), not in a converted copy made first.
    if not (isinstance(src, np.ndarray) and _converts_in_copy(dst._buffer, src, target)):
        src = np.asarray(src, dtype=target)
    host = src
    expected = dst._host_shape
    if host.shape != expected:
        try:
            host = np.broadcast_to(host, expected)
        except ValueError:
            raise ValueError(f"copyto() into an array whose values have shape {expected}: "
                             f"cannot broadcast shape {host.shape}") from None
    dst._upload(host)


#: An integer `arange` of at least this many values is filled by a kernel where
#: the array lives, not made by NumPy on the host and copied there.
_ARANGE_KERNEL_MIN = 1 << 16


def _arange_on_device(start, stop, step, dtype, device):
    """`arange` of integers, ``i32`` or ``i64``, filled by a kernel on ``device`` --
    in parallel on the CPU, with no copy to a GPU -- or None for NumPy's way: a
    short range, floats (whose rounding NumPy's arange defines), another type, or
    values ``dtype`` cannot hold. Its type without ``dtype`` is the host's: i32
    unless an end needs i64. On a GPU the host's way filled 22M ids with NumPy,
    converted and copied them: 0.22 s of a 0.31 s clip on jura."""
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
               for v in (start, stop, step)):
        return None
    start, stop, step = int(start), int(stop), int(step)
    if step == 0:
        return None                                  # NumPy's error
    n = len(range(start, stop, step))
    if n < _ARANGE_KERNEL_MIN:
        return None
    last = start + step * (n - 1)
    fits = integer_type_for_value(start) is i32 and integer_type_for_value(last) is i32
    if dtype is None:
        dtype = i32 if fits else i64
    else:
        dtype = as_dtype(dtype)
        if dtype not in (i32, i64) or (dtype == i32 and not fits):
            return None
    if dtype == i64 and not all(-2**63 <= v < 2**63 for v in (start, last)):
        return None                              # NumPy's way, as for any other type
    from tack.algorithms.copy import _affine_kernel
    out = empty((n,), dtype, device=device)
    with out.device:
        _affine_kernel(out, np.int64(start), np.int64(step), n)
    return out


def arange(start, stop=None, step=1, dtype=None, *, device=None) -> Array:
    """Makes an array of evenly spaced values in ``[start, stop)``, as ``np.arange``.

    Parameters
    ----------
    start : int or float
        The first value, or the end of the range when ``stop`` is not given
        (the range then starts at 0).
    stop : int or float, optional
        The end of the range, excluded.
    step : int or float, optional
        The spacing (default 1).
    dtype : tack.ScalarType, optional
        Type of the values; by default i32 for integer arguments (i64, then
        u64, if a value needs it), and the default float type
        (``get_default_float``) if any argument is a float.
    device : str or tack.Device, optional
        Device of the array; by default the default device.

    Returns
    -------
    Array
        The new one-dimensional array.

    Notes
    -----
    Integers are made in their integer type, so a range past 2**63 keeps
    every value (NumPy's own rounds through float64 there).
    """
    if stop is None:
        start, stop = 0, start
    filled = _arange_on_device(start, stop, step, dtype, device)
    if filled is not None:
        return filled
    integral = all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
                   for v in (start, stop, step))
    if integral and step != 0:
        # Integers in an integer type, made in it, so none is rounded: NumPy's
        # own arange goes through float64 for ends past i64 (2**63 and
        # 2**63 + 1 the same), whatever the type it is told after.
        start, stop, step = int(start), int(stop), int(step)
        n = len(range(start, stop, step))
        if dtype is None:
            ends = (start, start + step * (n - 1)) if n else (start, stop)
            dtype = integer_type_for_range(*ends)
        dtype = as_dtype(dtype)
        if dtype.numpy_dtype.kind in "iu":
            return array(np.arange(start, stop, step, dtype=dtype.numpy_dtype), dtype,
                         device=device)
    values = np.arange(start, stop, step)
    if dtype is None:
        dtype = _host_dtype(values, [start, stop, step])
        if values.size == 0 and values.dtype.kind in 'iu':
            dtype = i32 if all(integer_type_for_value(int(v)) is i32 for v in (start, stop)) else i64
    return array(values, dtype, device=device)


def concat(arrays) -> Array:
    """Joins arrays end to end into a new one-dimensional array.

    Parameters
    ----------
    arrays : sequence of Array
        Arrays of one element type on one device, where the copy runs.

    Returns
    -------
    Array
        The new array.

    Raises
    ------
    ValueError
        If no array is given, or the arrays are in different devices' memory.
    TypeError
        If the arrays differ in element type.
    """
    arrays = list(arrays)
    if not arrays:
        raise ValueError("concat requires at least one array")
    dt = arrays[0].dtype
    for a in arrays[1:]:
        if a.dtype != dt:
            raise TypeError(
                f"concat: all arrays must have the same dtype, got {dt} and {a.dtype}")
    from tack.runtime.dispatch import same_device
    same_device("concat()", arrays)
    total = sum(a.size for a in arrays)
    result = empty((total,), dt, device=arrays[0]._backend)
    from tack.algorithms.copy import copy_with_offset
    offset = 0
    for a in arrays:
        copy_with_offset(a, result, offset, a.size)
        offset += a.size
    return result


def from_dlpack(x, *, device=None, copy: bool = False) -> Array:
    """Makes a Tack array from a DLPack capsule or any object with ``__dlpack__``, without copying.

    The array shares memory with the source and holds it for as long as the
    array lives; device tensors work as well as host ones.

    Parameters
    ----------
    x : PyCapsule or object with ``__dlpack__``
        The tensor: a PyTorch tensor, a CuPy or NumPy array, a VTK capsule.
    device : str or tack.Device, optional
        Device of the array, which must be able to wrap the tensor; by default
        the default device when it can, else the tensor's own, as the array
        API's ``from_dlpack`` does.
    copy : bool, optional
        Whether to make an independent array instead (default ``False``).

    Returns
    -------
    Array
        The array.

    Raises
    ------
    RuntimeError
        If ``device`` cannot wrap the tensor.
    ValueError
        If the capsule was already consumed, the tensor has a null pointer, is
        not C-contiguous, or is on a DLPack device type Tack cannot import
        (``kDLMetal`` among them).
    TypeError
        If the tensor's element type has no Tack counterpart, or is a
        vectorized type.

    Notes
    -----
    The Metal backend reads host memory but cannot turn a host pointer into
    the MTLBuffer an array needs, so with Metal as the default a host tensor
    becomes a CPU array, and ``device="metal"`` refuses it and says so.
    """
    if copy:
        if isinstance(x, np.ndarray) or hasattr(x, "__dlpack__"):
            host = x if isinstance(x, np.ndarray) else np.from_dlpack(x)
            return array(host, device=device)
        # A raw capsule has no __dlpack__ for NumPy to call: imported as Tack
        # imports one, then copied.
        from tack.lang.dlpack import dlpack_to_array
        out = dlpack_to_array(x).copy()
        return out if device is None else out.to_device(device)

    from tack.lang.dlpack import dlpack_to_array
    return dlpack_to_array(x, device=device)


def memory_space(ptr, *, device=None) -> str:
    """Finds the memory space a pointer is in.

    Parameters
    ----------
    ptr : int
        The pointer.
    device : str or tack.Device, optional
        The device whose runtime answers; by default the default device.

    Returns
    -------
    str
        One of:

        - ``'cpu'``: unregistered host memory (``malloc``, ``new``)
        - ``'cuda'``: CUDA device memory (``cudaMalloc``)
        - ``'cuda_pinned'``: CUDA pinned host memory (``cudaMallocHost``)
        - ``'cuda_managed'``: CUDA unified memory (``cudaMallocManaged``)
        - ``'hip'``: HIP device memory (``hipMalloc``)
        - ``'hip_pinned'``: HIP pinned host memory (``hipHostMalloc``)
        - ``'hip_managed'``: HIP unified memory (``hipMallocManaged``)
        - ``'level_zero'``: Level Zero device or shared memory
          (``zeMemAllocDevice``, ``zeMemAllocShared``)
    """
    return _target(device).memory_space(ptr)


def array_from_ptr(ptr, shape, dtype, *, device=None, writable: bool = False) -> Array:
    """Wraps existing memory as a Tack array, without copying.

    It serves interop with external libraries (pycuda, CuPy, Catalyst) and
    device pointers a simulation framework hands over. The array does not
    own the memory: Tack never frees it.

    Parameters
    ----------
    ptr : int or numpy.ndarray or MTLBuffer
        The memory: on the CPU an address or a NumPy array; on Metal an
        MTLBuffer, or a NumPy array of host memory that is a buffer Tack
        handed out or lies on whole pages; on CUDA, HIP and Level Zero a
        device address.
    shape : int or tuple of int
        The array's dimensions, counting elements.
    dtype : tack.ScalarType or ElementType or numpy.dtype
        Type of one element (``tack.f32``, ``tack.vec3()``, ``np.int32``, ...).
    device : str or tack.Device, optional
        The device whose memory this is; by default the default device.
    writable : bool, optional
        Whether kernels and host writes may store to it (default ``False``).

    Returns
    -------
    Array
        The array over the memory.

    Raises
    ------
    ValueError
        If the pointer's memory space does not match the device's (a CPU
        pointer with the CUDA backend, say).
    TypeError
        If a CUDA, HIP or Level Zero pointer is not an address, or Metal is
        given host memory it cannot wrap.
    """
    from tack.runtime.kernel_utils import as_address

    shape = _array_shape(shape)
    dtype = as_dtype(dtype)
    if isinstance(dtype, ElementType):
        scalar = dtype.scalar_dtype
        storage = (int(math.prod(shape)) * dtype.size,)
    else:
        scalar, storage = dtype, shape
    backend = _target(device)
    _check_dtype(backend, scalar)

    # Validate the pointer's memory space against what this backend expects,
    # on backends that distinguish device memory; Metal MTLBuffer objects
    # and CPU numpy arrays are not addresses and need no check. Any form a
    # device pointer arrives in -- int, numpy integer, CUdeviceptr -- is
    # checked, not only a Python int.
    if backend.device_memory_spaces:
        if as_address(ptr) is None:
            raise TypeError(
                f"array_from_ptr() on the {backend.label} backend takes a "
                f"device address (an integer, or an object int() accepts), "
                f"not {type(ptr).__name__}.")
        space = backend.memory_space(ptr)
        if space not in backend.device_memory_spaces:
            raise ValueError(
                f"Pointer is in '{space}' memory but the device is "
                f"'{backend.label}'. array_from_ptr() requires a device "
                f"pointer. Use tack.array() to copy host data to the device.")

    buf = backend.wrap_ptr(ptr, scalar, storage)
    return _array_view(dtype, shape, buf, writable=writable, device=backend)


class Texture3D:
    """Holds a 3D texture over a snapshot of an array, sampled trilinearly.

    ``tack.texture3d(array, shape=(W, H, D))`` makes one. In kernels,
    ``tex.sample(u, v, w)`` samples at normalized ``[0, 1]`` coordinates.

    The texture copies the array's data when it is made, and again on
    ``update()``; writes to the array in between do not reach it, on every
    backend. Where the backend samples in hardware the copy is a texture
    image (a CUDA or HIP array, an MTLTexture, a Level Zero image); elsewhere
    it is a private array the generated code interpolates in software.
    Either way the texture owns it, so it is released with the texture.

    Parameters
    ----------
    source_array : Array
        An f32 array of ``W * H * D`` elements, x varying fastest.
    shape_3d : tuple of (int, int, int)
        The ``(W, H, D)`` dimensions.
    interp : str, optional
        Interpolation mode (default ``'linear'``, the only one implemented).

    Raises
    ------
    ValueError
        If the array is not f32, the shape does not hold its elements, or
        ``interp`` is not ``'linear'``.
    """

    def __init__(self, source_array: Array, shape_3d: tuple, interp: str = 'linear'):
        # Every hardware path builds a single-channel 32-bit float image,
        # so f64 data would be reinterpreted rather than converted.
        if source_array.dtype is not f32:
            raise ValueError(
                f"texture3d requires an f32 array, got {source_array.dtype}; "
                f"convert it first with array.astype(tack.f32)")
        # The generated code interpolates linearly on every backend; nothing
        # implements another mode.
        if interp != 'linear':
            raise ValueError(
                f"texture3d supports interp='linear' only, got {interp!r}")
        shape_3d = tuple(int(s) for s in shape_3d)
        W, H, D = shape_3d
        if W * H * D != source_array.size:
            raise ValueError(
                f"texture3d shape {shape_3d} holds {W * H * D} elements, but "
                f"the array has {source_array.size} elements")
        self.array = source_array
        self.shape_3d = shape_3d   # (W, H, D) logical 3D shape
        self.interp = interp

        # The texture lives where its array does, and kernels sampling it run
        # there (``dispatch.launch_backend`` reads ``_device``).
        backend = self._device = source_array._backend
        if backend.texture_in_hardware(shape_3d):
            self._storage = backend.create_texture_image(shape_3d)
        else:
            self._storage = Array(f32, (source_array.size,),
                                  _allocate(backend, f32, (source_array.size,)),
                                  device=backend)
        self.update()

    def update(self):
        """Copies the array's current data into the texture.

        Sampling after this sees the array as it is now, on every backend.
        """
        if isinstance(self._storage, Array):
            from tack.algorithms.copy import copy as _copy
            _copy(self.array.reshape((self.array.size,)), self._storage,
                  self.array.size)
        else:
            self._storage.upload(self.array)

    @property
    def dtype(self):
        return self.array.dtype

    def sample(self, u, v, w):
        """Samples the texture trilinearly inside a kernel.

        Parameters
        ----------
        u : float
            Normalized x coordinate, in ``[0, 1]``.
        v : float
            Normalized y coordinate, in ``[0, 1]``.
        w : float
            Normalized z coordinate, in ``[0, 1]``.

        Returns
        -------
        float
            The interpolated value.

        Raises
        ------
        RuntimeError
            If called from Python rather than inside a ``@tack.kernel``.
        """
        raise RuntimeError("Texture3D.sample() can only be used inside a @tack.kernel")



# How a kernel names an SOA array's components: the parameter `a` becomes
# one parameter per component, in its place, and dispatch passes the
# component arrays there (`kernel_utils._flatten_soa`).
_SOA_PREFIX = "__soa"


def soa_param_names(name: str, n: int) -> tuple:
    """The kernel parameters standing for the ``n`` components of ``name``."""
    return tuple(f"{_SOA_PREFIX}{c}__{name}" for c in range(n))


def soa_component(param: str):
    """``(name, c)`` if ``param`` is component ``c`` of the SOA array ``name``, else None."""
    if not param.startswith(_SOA_PREFIX):
        return None
    c, sep, name = param[len(_SOA_PREFIX):].partition("__")
    return (name, int(c)) if sep and c.isdigit() else None
