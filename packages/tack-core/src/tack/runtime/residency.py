# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Spilling device arrays to host memory, and keeping them resident while used.

The device memory plan's steps 4 to 6 (``docs/design/plans/device-memory.md``,
D5 to D8; #387). On CUDA, HIP and Level Zero, where a device's memory is its
own (not an integrated GPU), Tack frees the device memory of arrays it is not
using when an allocation fails, or before one would take its arrays past a
budget (`set_memory_budget`), keeping their values in ordinary host memory.

- **Who is spilled.** Only allocations `tack.empty` made (``lang.array._allocate``
  registers them, `register`): never memory Tack cannot move (a wrapped
  pointer, memory handed out through DLPack or ``share()``, exportable or MPI
  memory), nor a kernel's scalar packs or array table, nor an array a pending
  operation has pinned. A view is never spilled alone: its root is, and every
  view reads its root's pointer when used (D5), so it follows.
- **In what order** (D7): copies of other devices' arrays first (`tack.Array.on`,
  ``run_on``), then arrays whose host copy is still current (nothing to copy),
  then the rest, least recently used first within each.
- **A spilled array** has no device memory; its host buffer is its home. Host
  reads and writes (``numpy()``, ``a[i]``, ``from_numpy``, ``fill``) use the host
  buffer and leave it spilled. A pointer read restores it: device memory is
  allocated again (which may spill others), the host buffer copied in, and the
  host buffer kept as a read copy, current until the next write, so spilling it
  again costs no copy.
- **Residency** (D6). Each backend has one reentrant lock (`_residency`; Level
  Zero's ``_launch_lock``), held from before an operation reads a pointer until
  the operation is queued, so a spill on another thread runs before or after,
  never between. The spill's copy out and the free are queued after work already
  queued, so that work completes against live memory. An operation that may
  restore several arrays first pins them all (`holding`), so restoring one
  cannot spill another whose pointer it read.

`Resident` is the buffers' side: CUDA's, HIP's and Level Zero's buffer classes
derive from it ahead of their storage class (``CUDABuffer(Resident,
_CUDAStorage)``), which supplies `_new_memory` and `_free_memory`.
"""

import contextlib
import itertools
import os
import threading
import weakref

import numpy as np

from tack.runtime import memory_stats

# Use stamps: every pointer read takes the next one, so the least recently
# used root has the smallest.
_ticks = itertools.count(1)

#: ``TACK_SPILL=0`` turns spilling off on every device (accounting and the
#: budget's report stay).
_SPILL_OFF = os.environ.get("TACK_SPILL", "").strip().lower() in ("0", "false", "no", "off")


class Resident:
    """A device buffer that can be spilled to host memory and restored.

    It goes first among a backend buffer's bases, so its methods wrap the
    storage class's: a spilled buffer's host reads and writes go to its host
    copy, and everything else runs the storage class's code with the buffer
    pinned (`holding`), its pointer read through `_device_ptr`, which restores
    it. A view (``_View`` over a subclass of this) reads its root's state.

    The storage class supplies `_new_memory` (allocate the device memory and
    return the pointer, raising ``DeviceMemoryError``) and `_free_memory`
    (free a pointer after the work queued so far).
    """

    # What a root keeps (a view reads its root's, never its own; `_NOT_VIEWED`
    # in ``lang.array`` keeps a view from copying these):
    _spiller = None         # the backend that may spill it (`register`), or None: never
    _spilled = False        # no device memory: `_host` is the home
    _host = None            # flat host copy: the home while spilled, else a read
    _host_version = -1      # copy, current while this equals the root's `version`
    _pins = 0               # operations being prepared that use it, on any thread
    _used = 0               # use stamp (`_ticks`)
    _copy = False           # a copy of another device's array (`tack.Array.on`)
    _ptr = None             # the device pointer: None while spilled, and in a view

    # Nothing here reads a buffer's ``__dict__``: in CPython 3.13 that turns the
    # object's attribute storage into an ordinary dict for good, and every
    # attribute read on it after is slower (1.4 us a launch on mustafar, most
    # of it in code that never touches residency). A view's ``_root`` and
    # ``_start`` have no class default, since ``getattr(buffer, "_root",
    # buffer)`` (``lang.array``, DLPack) must find none on a root.

    #: The type a view's pointer takes (Level Zero's calls take ``c_void_p``).
    _view_pointer = int

    # ── The pointer ─────────────────────────────────────────────────

    @property
    def _device_ptr(self):
        # Read on every launch for every array, so a resident root's pointer is
        # one attribute read; views and spilled roots go the long way.
        ptr = self._ptr
        if ptr is not None:
            self._used = next(_ticks)
            return ptr
        return self._pointer_slowly()

    #: What a launch reads: the same, one property rather than the storage
    #: class's ``device_ptr`` over `_device_ptr` (HIP's and Level Zero's only
    #: return it; CUDA's buffer adds its context check).
    device_ptr = property(_device_ptr.fget)

    def _pointer_slowly(self):
        root = getattr(self, "_root", None)
        if root is not None:
            # A view: its root's pointer now, plus its offset (D5).
            return self._view_pointer(
                root.address + self._start * root._numpy_dtype.itemsize)
        if self._spilled:
            self._restore()
            self._used = next(_ticks)
        return self._ptr

    @_device_ptr.setter
    def _device_ptr(self, value):
        self._ptr = value

    def _owned_pointer(self):
        """The root's device pointer, or None when it has none (spilled, or never
        allocated): what ``__del__`` frees. Reads no property, so it restores
        nothing."""
        return self._ptr

    def _view_fields(self, start, count):
        # A view reads its pointer from its root at use (`_device_ptr`), so none
        # is computed here: reading the root's would restore a spilled root.
        return {"_shape": (count,), "_nbytes": count * self._numpy_dtype.itemsize}

    # ── Host access ─────────────────────────────────────────────────

    def _home(self):
        """``(root, start, count)``: the root buffer and this buffer's scalar range
        in it."""
        return (getattr(self, "_root", self), getattr(self, "_start", 0),
                self._nbytes // self._numpy_dtype.itemsize)

    def to_numpy(self) -> np.ndarray:
        root, start, count = self._home()
        owner = root._spiller
        if owner is None:
            return super().to_numpy()
        with owner._residency:
            if root._spilled:
                return root._host[start:start + count].reshape(self._shape).copy()
            root._pins += 1
        try:
            return super().to_numpy()
        finally:
            _unpin(owner, (root,))

    def read_range(self, start: int, count: int) -> np.ndarray:
        root, first, size = self._home()
        owner = root._spiller
        if owner is None:
            return super().read_range(start, count)
        with owner._residency:
            if root._spilled:
                if start < 0 or count < 0 or start + count > size:
                    raise IndexError(f"elements [{start}, {start + count}) are outside a "
                                     f"buffer of {size} elements")
                return root._host[first + start:first + start + count].copy()
            root._pins += 1
        try:
            return super().read_range(start, count)
        finally:
            _unpin(owner, (root,))

    def from_numpy(self, arr: np.ndarray):
        root, start, count = self._home()
        owner = root._spiller
        if owner is None:
            return super().from_numpy(arr)
        with owner._residency:
            if root._spilled:
                root._host[start:start + count] = np.asarray(
                    arr, dtype=self._numpy_dtype).reshape(-1)
                return None
            root._pins += 1
        try:
            return super().from_numpy(arr)
        finally:
            _unpin(owner, (root,))

    def fill_bytes(self, pattern):
        root, start, count = self._home()
        owner = root._spiller
        if owner is None:
            return super().fill_bytes(pattern)
        with owner._residency:
            if root._spilled:
                target = root._host[start:start + count].view(np.uint8)
                target[...] = np.resize(np.frombuffer(bytes(pattern), np.uint8), target.size)
                return True
            root._pins += 1
        try:
            return super().fill_bytes(pattern)
        finally:
            _unpin(owner, (root,))

    def export_memory(self):
        root = getattr(self, "_root", self)
        owner = root._spiller
        if owner is None:
            return super().export_memory()
        with holding(owner, (self,)):
            return super().export_memory()

    def share(self):
        """Hand this memory outside Tack: restored if spilled, and never spilled
        again, since the pointer leaves Tack."""
        root = getattr(self, "_root", self)
        owner = root._spiller
        if owner is not None:
            with owner._residency:
                if root._spilled:
                    root._restore()
                unregister(root)
                root._host = None           # written outside Tack from now on
        return super().share()

    # ── Spilling and restoring (roots, under the owner's `_residency`) ──

    def _spill(self) -> int:
        """Free this root's device memory, its values kept in host memory: the
        bytes freed."""
        owner = self._spiller
        ptr = self._ptr
        if ptr is None or self._spilled:
            return 0
        if self._host is None or self._host_version != self.version:
            # Queued after the work before it, which may write it, and waited for.
            self._host = super().to_numpy().reshape(-1)
            self._host_version = self.version
        self._ptr = None
        self._spilled = True
        owner._spilled_now += 1
        self._free_memory(ptr)              # after the work queued so far
        memory_stats.spilled(self)
        return self._nbytes

    def _restore(self):
        """Give a spilled root device memory again, its host buffer copied in and
        kept as a read copy."""
        owner = self._spiller
        with owner._residency:
            if not self._spilled:
                return
            self._pins += 1                 # not spilled again by its own allocation
            try:
                ptr = allocate(owner, self._nbytes, self._new_memory)
            finally:
                self._pins -= 1
            self._ptr = ptr
            self._spilled = False
            owner._spilled_now -= 1
            memory_stats.restored(self)
            super().from_numpy(self._host)  # queued; the host buffer stays
            self._host_version = self.version

def _unpin(owner, roots):
    with owner._residency:
        for root in roots:
            root._pins -= 1


def _root_of(buffer):
    return getattr(buffer, "_root", buffer)


@contextlib.contextmanager
def holding(backend, buffers, written=()):
    """Hold ``backend``'s residency lock with ``buffers``' roots pinned and
    resident: for an operation that reads their pointers and queues its work
    inside the block (a launch, a reduction, a texture upload). Every root is
    pinned before any is restored, so restoring one cannot spill another.

    ``written`` holds the ``id`` of each root the operation may write. A launch
    counts its stores (``DeviceBuffer.version``) before it gets here, so a
    root restored for it would take its host buffer for current with the new
    revision, and spilling it again would keep the values from before the
    launch: such a root's host buffer is marked stale instead."""
    with backend._residency:
        roots = []
        seen = set()
        for buffer in buffers:
            root = _root_of(buffer)
            if getattr(root, "_spiller", None) is not None and id(root) not in seen:
                seen.add(id(root))
                roots.append(root)
        for root in roots:
            root._pins += 1
        try:
            for root in roots:
                if root._spilled:
                    root._restore()
                    if id(root) in written:
                        root._host_version = -1
            yield
        finally:
            for root in roots:
                root._pins -= 1


class Launching:
    """A launch's residency, for a backend whose ``execute`` is not
    `GPUBackend.execute` (which does the same inline, sparing an object per
    launch): the backend's lock held, and once it is, if any of the backend's
    arrays is spilled, the launch's arrays pinned and restored (`holding`).
    Deciding after taking the lock means no spill on another thread comes
    between the decision and the pointer reads."""

    __slots__ = ("_args", "_backend", "_effective", "_held", "_written")

    def __init__(self, backend, kernel_args, written=(), effective_args=None):
        self._backend = backend
        self._args = kernel_args
        # The arrays the launch may store to: ``(index, name)`` of each in
        # ``effective_args`` (`KernelVariant.written_arrays`), or with no
        # ``effective_args``, the arrays themselves.
        self._written = written
        self._effective = effective_args
        self._held = None

    def __enter__(self):
        backend = self._backend
        backend._residency.acquire()
        if backend._spilled_now:
            try:
                written = self._written if self._effective is None else \
                    [self._effective[i] for i, _ in self._written]
                held = holding(backend, [a._buffer for a in self._args
                                         if hasattr(a, "_buffer")],
                               {id(_root_of(a._buffer)) for a in written})
                held.__enter__()
            except BaseException:
                backend._residency.release()
                raise
            self._held = held
        return self

    def __exit__(self, *exc):
        try:
            if self._held is not None:
                self._held.__exit__(*exc)
        finally:
            self._backend._residency.release()
        return False


def resident(buffers):
    """`holding` for ``buffers`` on the backend that may spill them, or nothing
    when none may be spilled: for code that has buffers, not their backend."""
    for buffer in buffers:
        owner = getattr(_root_of(buffer), "_spiller", None)
        if owner is not None:
            return holding(owner, buffers)
    return contextlib.nullcontext()


def spills(backend) -> bool:
    """Whether ``backend`` spills arrays to host memory: a device with memory of
    its own (CUDA, HIP, Level Zero, not integrated), unless ``TACK_SPILL=0``."""
    return not _SPILL_OFF and bool(getattr(backend, "spills", False))


def register(backend, buffer, copy=False):
    """Make ``buffer``, just allocated on ``backend`` by `tack.empty`, one the
    backend may spill, if both can."""
    if not isinstance(buffer, Resident) or not spills(backend) or hasattr(buffer, "_root"):
        return
    if getattr(buffer, "_shared", False) or not getattr(buffer, "_owned", True):
        return
    buffer._spiller = backend
    buffer._copy = bool(copy)
    buffer._used = next(_ticks)
    backend._spillables.add(buffer)


def unregister(root):
    """Never spill ``root`` again (its memory was handed out)."""
    owner = root._spiller
    if owner is not None:
        owner._spillables.discard(root)
        root._spiller = None


def spill(backend, nbytes) -> int:
    """Spill ``backend``'s unpinned arrays, in D7's order, until at least
    ``nbytes`` are freed or none is left: the bytes freed."""
    with backend._residency:
        candidates = [r for r in list(backend._spillables)
                      if not r._spilled and r._pins == 0 and r._spiller is backend]
        candidates.sort(key=lambda r: (0 if r._copy else
                                       1 if r._host is not None and r._host_version == r.version
                                       else 2, r._used))
        freed = 0
        for root in candidates:
            if freed >= nbytes:
                break
            freed += root._spill()
        return freed


def allocate(backend, nbytes, make, failed=False):
    """``make()``, an allocation of ``nbytes`` on ``backend``, with room made for
    it: spilling first if it would take Tack's arrays past the device's budget
    (`set_memory_budget`), and if it fails, collecting Python's garbage,
    waiting for the device, emptying its caches and trying again, then spilling
    until it succeeds or nothing is left to spill, when ``DeviceMemoryError``
    reaches the caller. On a device that does not spill, the retry after the
    collection is all. ``failed``: the caller tried ``make()`` once already, with
    no budget to meet, and it failed."""
    count = memory_stats._count_of(backend)
    spilling = spills(backend)
    if not failed:
        budget = count.budget
        if spilling and budget is not None and count.live + nbytes > budget:
            spill(backend, count.live + nbytes - budget)
        try:
            return make()
        except MemoryError:
            pass
    import gc

    gc.collect()
    backend.synchronize()
    backend.release_memory()        # what the collection gave back to a cache
    if not spilling:
        return make()
    while True:
        try:
            return make()
        except MemoryError:
            if not spill(backend, max(nbytes, 1)):
                raise
        backend.synchronize()           # the spilled memory's frees complete
        backend.release_memory()


def set_memory_budget(limit, device=None):
    """Limits what Tack's arrays hold on a device.

    Before an allocation would take Tack's arrays on the device past the budget,
    the arrays used least recently are spilled to host memory (CUDA, HIP and
    Level Zero; not on an integrated GPU). Where nothing more can be spilled,
    and on devices that do not spill (the CPU, Metal, an integrated GPU), the
    allocation is made anyway and counted in ``memory_info().over_budget``: the
    budget asks Tack to use less where it can, and never fails an allocation the
    device has room for. It covers Tack's arrays only, not memory other
    libraries or processes hold on the same device; a fraction of the free
    memory leaves room for theirs.

    Parameters
    ----------
    limit : int or float or None
        Bytes (an int), or a float in ``(0, 1]``: that fraction of the device's
        free memory now, as its driver reports it. None removes the budget.
    device : str or tack.Device, optional
        The device, or None for the default device.

    Returns
    -------
    int or None
        The budget in bytes, or None.

    Raises
    ------
    ValueError
        If ``limit`` is negative, a float outside ``(0, 1]``, or a fraction on a
        device whose driver reports no free memory.
    """
    backend = memory_stats._backend(device)
    count = memory_stats._count_of(backend)
    if limit is None:
        _set_budget(count, None)
        return None
    if isinstance(limit, float):
        if not 0.0 < limit <= 1.0:
            raise ValueError(f"a fractional budget is in (0, 1], not {limit}")
        try:
            free, _ = backend.device_memory()
        except Exception:
            free = None
        if free is None:
            raise ValueError(f"{backend.label} reports no free memory to take a fraction "
                             f"of; give the budget in bytes")
        limit = int(free * limit)
    limit = int(limit)
    if limit < 0:
        raise ValueError(f"a budget is at least 0 bytes, not {limit}")
    _set_budget(count, limit)
    if spills(backend) and count.live > limit:
        spill(backend, count.live - limit)
    return limit


def _set_budget(count, limit):
    with memory_stats._lock:
        memory_stats.budgets += (limit is not None) - (count.budget is not None)
        count.budget = limit


def init_residency(backend, lock=None):
    """Give ``backend`` its residency lock (``lock``, or a new reentrant one),
    the weak registry of arrays it may spill, and the count of those spilled."""
    backend._residency = lock if lock is not None else threading.RLock()
    backend._spillables = weakref.WeakSet()
    backend._spilled_now = 0
