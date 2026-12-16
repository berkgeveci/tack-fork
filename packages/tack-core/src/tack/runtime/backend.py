# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The contract every Tack backend implements.

Backends were duck-typed: the contract had to be reconstructed by reading
five files, and callers asked what a backend could do by probing for
methods —

    if hasattr(backend, 'reduce_array'):     # does it reduce on device?
    if hasattr(backend, 'memory_space'):     # can it classify a pointer?
    if "CUDA" in type(backend).__name__:     # which backend is this?

That answers "is this method defined" rather than "is this supported",
which is not the same question and drifted apart. `supports_f64` existed
on Level Zero alone, so `getattr(backend, 'supports_f64', True)` reported
True for Metal, which has no f64 at all — and three test files worked
around it by comparing the arch name to the string "metal". Meanwhile
`memory_space()` was missing on Metal and Level Zero, so `tack.memory_space()`
silently answered `"cpu"` for a Level Zero device pointer.

Capabilities are now declared. A backend states what it supports; callers
read the attribute. Anything derivable is derived, so there is one source
of truth: `supports_f64` comes from `supported_dtypes`, and nothing else
needs to be kept in step with it.

This class deliberately does not force `execute()` into a template method.
Backends already share that path through `kernel_utils.resolve_variant()`;
what was missing was the declared contract around it.
"""

from tack.lang.types import ScalarType, f64


class DeviceMemoryError(MemoryError):
    """A device allocation ran out of memory. Every backend raises it (the CPU's
    NumPy raises its base, ``MemoryError``), so ``tack.empty`` can collect
    Python's garbage and try once more: a dropped array held in a reference
    cycle keeps its device memory until the cycle collector runs, which counts
    objects, not device memory."""


class Backend:
    """Defines what a compute backend provides.

    Subclasses declare their capabilities as class attributes (or set them in
    ``__init__`` when they depend on the device, as Level Zero does for f64)
    and implement the methods below.
    """

    # ── Identity ─────────────────────────────────────────────────────

    #: Device type, as a device spec writes it (`tack.device("cuda")`).
    name: str = "unknown"

    #: Which of the type's devices this backend drives: N in ``"cuda:N"``,
    #: the device's number on its runtime (CUDA's device ordinal, HIP's
    #: device id, the index among the Level Zero driver's devices).
    ordinal: int = 0

    #: Whether the type has more than one device to reach: the constructor
    #: then takes ``ordinal=`` (None for `current_ordinal`'s), and
    #: `device_count` says how many there are.
    multi_device: bool = False

    @classmethod
    def device_count(cls) -> int:
        """Counts the devices of this type the machine has.

        Returns
        -------
        int
            The number of devices.
        """
        return 1

    @classmethod
    def current_ordinal(cls) -> int:
        """Gives the device a bare spec (``"cuda"``) names.

        Returns
        -------
        int
            The device the calling thread already uses, as another library may
            have chosen it.
        """
        return 0

    #: How the backend is written in messages meant for people. Defaults to
    #: `name`; backends whose arch id is not how you would spell it in prose
    #: (metal → Metal, level_zero → Level Zero) override it.
    display_name: str = ""

    # ── Capabilities ─────────────────────────────────────────────────

    #: Scalar types this backend accepts as array dtypes. Dispatch checks
    #: every array argument against this set.
    supported_dtypes: frozenset[ScalarType] = frozenset()

    #: True when `reduce_array()` runs reductions on the device. When
    #: False, `Array.sum()`/`min()`/`max()` fall back to numpy on the host.
    supports_device_reductions: bool = False

    #: Native workgroup execution for shared memory, barriers, local thread
    #: IDs and block reductions. This does not promise uniform participation,
    #: supported atomic types/scopes, or safe partial-workgroup execution.
    supports_workgroups: bool = False

    #: Whether kernels read `ArrayTable` arguments (``table[b, k]``): the
    #: generator emits `IRIndirectLoad`, and a launch makes the table's
    #: arrays reachable through their addresses (`DeviceBuffer.device_address`).
    reads_array_tables: bool = False

    #: Whether `tack.inspect` shows this backend's kernels. The Warp backend
    #: says no: its generated code is Warp's Python, which Warp compiles
    #: further out of Tack's sight; inspect the kernel on another device.
    supports_inspect: bool = True

    #: Keyword options `tack.device()` forwards to this backend's constructor.
    #: Anything else is rejected there, so a misspelt or misdirected option
    #: cannot be silently dropped.
    device_options: frozenset[str] = frozenset()

    #: Memory-space names (as returned by `memory_space()`) that a pointer
    #: must be in for `array_from_ptr()` to wrap it. Empty means this
    #: backend does not distinguish, so no check is made.
    device_memory_spaces: frozenset[str] = frozenset()

    #: Appended to the error when `from_dlpack` refuses a tensor this
    #: backend cannot wrap, for backends whose reason the DLPack device
    #: type does not convey. Metal sets it: its own memory is
    #: host-addressable, so "cannot address it" is the wrong summary and
    #: would send a reader looking for the wrong problem.
    dlpack_refusal_note: str = ""

    @property
    def supported_atomic_dtypes(self) -> frozenset[ScalarType]:
        """Gives the global array types that support atomic add, min and max on this target."""
        from tack.lang.atomic_support import ATOMIC_DTYPES
        return ATOMIC_DTYPES.get(self.name, frozenset()) & self.supported_dtypes

    @property
    def supports_f64(self) -> bool:
        """Says whether kernels can be dispatched with f64 arrays.

        It derives from ``supported_dtypes``, so the two cannot disagree.
        """
        return f64 in self.supported_dtypes

    @property
    def memory_domain(self) -> tuple:
        """Gives what an array's memory is valid in.

        Two backends with one domain can use each other's arrays (two CPU
        backends with different thread counts, say). CUDA and Level Zero add
        their context, since a pointer belongs to one.
        """
        return (self.name, self.ordinal)

    @property
    def label(self) -> str:
        """Gives the backend's name as a message should show it."""
        return self.display_name or self.name

    # ── Required of every backend ────────────────────────────────────

    def allocate_array(self, dtype: ScalarType, shape: tuple[int, ...],
                       exportable: bool = False):
        """Allocates storage for an array; subclasses implement it.

        Parameters
        ----------
        dtype : tack.ScalarType
            The scalar component type.
        shape : tuple of int
            The scalar storage dimensions.
        exportable : bool, optional
            Whether ``export_memory`` must be able to hand the memory out
            (default ``False``).

        Returns
        -------
        tack.lang.array.DeviceBuffer
            The storage.
        """
        raise NotImplementedError

    def wrap_ptr(self, ptr, dtype: ScalarType, shape: tuple[int, ...]):
        """Wraps existing memory as storage, without copying; subclasses implement it.

        Parameters
        ----------
        ptr : int or object
            The memory: an address, or a backend-specific buffer object.
        dtype : tack.ScalarType
            The scalar component type.
        shape : tuple of int
            The scalar storage dimensions.

        Returns
        -------
        tack.lang.array.DeviceBuffer
            The storage over the memory.
        """
        raise NotImplementedError

    def addresses_dlpack(self, device_type: int, device_id: int) -> bool:
        """Says whether this backend can wrap a DLPack tensor of a device without copying.

        ``from_dlpack`` may then put the tensor here. By default it answers by
        the backend's name (``lang/dlpack.py``'s ``_DEVICE_BACKENDS``) and, for a
        type with several devices, its ordinal; the Warp backend answers for the
        one device it drives.

        Parameters
        ----------
        device_type : int
            The DLPack device type.
        device_id : int
            The DLPack device id.

        Returns
        -------
        bool
            Whether the tensor can be wrapped here.
        """
        from tack.lang.dlpack import _DEVICE_BACKENDS
        return self.name in _DEVICE_BACKENDS.get(device_type, ()) and (
            not self.multi_device or self.ordinal == device_id)

    def mpi_direct(self, buffer) -> bool:
        """Says whether a GPU-aware MPI may read and write a buffer's memory as it is.

        ``tack.communication.World(comm, gpu_aware=True)`` asks. Where the answer
        is no, the exchange goes through ``allocate_mpi_array``'s memory instead.

        Parameters
        ----------
        buffer : tack.lang.array.DeviceBuffer
            The storage to send or receive.

        Returns
        -------
        bool
            ``True`` by default; CUDA and HIP say no for their stream-ordered
            pools, which Cray MPICH cannot export and MVAPICH-Plus's UCX takes for
            host memory.
        """
        return True

    def allocate_mpi_array(self, dtype: ScalarType, shape: tuple[int, ...]):
        """Allocates storage a GPU-aware MPI reads and writes directly (see ``mpi_direct``).

        Parameters
        ----------
        dtype : tack.ScalarType
            The scalar component type.
        shape : tuple of int
            The scalar storage dimensions.

        Returns
        -------
        tack.lang.array.DeviceBuffer
            The storage; by default what ``allocate_array`` gives.
        """
        return self.allocate_array(dtype, shape)

    def fill_array(self, array, value) -> bool:
        """Fills an array with one scalar the backend's own way.

        Parameters
        ----------
        array : tack.Array
            The array to fill.
        value : int or float
            The value.

        Returns
        -------
        bool
            Whether the backend filled it; ``False`` lets ``Array.fill`` fill the
            buffer in place.

        Notes
        -----
        The CPU backend runs a large fill as a kernel through its dispatch, so
        the threads first-touch the pages. GPU buffers fill on the device through
        ``DeviceBuffer.fill`` and need nothing here.
        """
        return False

    def execute(self, kernel, args, kwargs):
        """Compiles (or reuses) a kernel's variant and runs it; subclasses implement it.

        Parameters
        ----------
        kernel : tack.lang.kernel.Kernel
            The kernel.
        args : tuple
            Its positional arguments.
        kwargs : dict
            Its keyword arguments.
        """
        raise NotImplementedError

    # ── Optional, with honest defaults ───────────────────────────────

    def release_memory(self):
        """Frees memory kept for reuse, such as a cache of dropped arrays' buffers.

        An allocation that ran out of memory calls it before trying again
        (``lang.array._allocate``). This default frees nothing.
        """

    #: Whether the device's memory is the host's (Apple silicon, an integrated
    #: GPU): `tack.memory_info` reports it, and spilling to host memory would
    #: only copy within one RAM (the device-memory plan's D4).
    integrated = False

    #: Whether the device spills arrays to host memory when it runs out or
    #: passes a budget (`tack.runtime.residency`): CUDA, HIP and Level Zero,
    #: unless integrated.
    spills = False

    def memory_cached(self) -> int:
        """Bytes this backend keeps for reuse beyond its live arrays (a cache of
        dropped arrays' buffers, a pool's reserve), for `tack.memory_info`. 0 by
        default."""
        return 0

    def device_memory(self):
        """``(free, total)`` bytes of the device's memory as its driver reports
        them, for `tack.memory_info`; ``None`` for either it does not."""
        return None, None

    def synchronize(self):
        """Waits until every kernel launched so far has finished.

        Backends whose launches complete before ``execute`` returns need not
        override it.

        Notes
        -----
        Metal (as CUDA, HIP and Level Zero) queues launches and waits only when
        the host touches array memory, so ``tack.sync()``, which calls this, is
        how a caller timing kernels, or handing memory to a library Tack cannot
        see, waits.
        """

    def async_marker(self):
        """Marks the launches queued so far, for another thread to wait on.

        ``tack.sync_async`` waits on the mark in a worker thread so an
        ``asyncio`` loop keeps running.

        Returns
        -------
        object or None
            An object whose blocking ``wait()`` covers every launch queued so far
            and raises a launch's error as ``synchronize`` would; or ``None`` (the
            default), and the coroutine calls ``synchronize`` inline, which is
            right for a backend whose launches complete before returning.
        """
        return

    def memory_space(self, ptr) -> str:
        """Classifies where an integer pointer lives.

        Parameters
        ----------
        ptr : int
            The pointer.

        Returns
        -------
        str
            The memory space's name; this default says host memory (``'cpu'``),
            and backends with distinct device memory override it and list their
            answers in ``device_memory_spaces``.
        """
        return "cpu"

    def _store_texture_shapes(self, ir_func, effective_args):
        """Record Texture3D extents on the params, for codegen and the key.

        HIP and Level Zero override this to fall back to software sampling
        where the device has no texture hardware. `tack.inspect` calls it
        too, so the source it shows is the source dispatch would compile.
        """
        from tack.runtime.kernel_utils import _store_texture_shapes
        _store_texture_shapes(ir_func, effective_args)

    def cache_target(self):
        """Names what compiled code for this backend depends on besides the kernel.

        Returns
        -------
        str or None
            The device, compiler versions and options, as a string; or ``None``
            if this backend stores no compiled variants on disk. See
            ``disk_cache``.
        """

    def cache_targets(self):
        """Gives the targets a stored variant may be found under, most wanted first.

        Returns
        -------
        list of str
            ``cache_target()`` alone by default. A backend whose code takes
            another form where the first fails gives that form's target after
            its own (CUDA: its CUBIN's, then PTX's, which a process whose
            driver refused the CUBIN stored), so a lookup tries each before
            compiling.
        """
        target = self.cache_target()
        return [] if target is None else [target]

    def artifact_target(self, payload):
        """Gives the target a compiled variant's code is for: what its disk key names.

        Parameters
        ----------
        payload : object
            The compiled variant's payload.

        Returns
        -------
        str or None
            ``cache_target()`` by default. A backend whose target can change
            while it compiles answers from the payload itself (CUDA: PTX or a
            CUBIN), so a variant is stored under what it holds, whatever another
            thread changed meanwhile.
        """
        return self.cache_target()

    def variant_artifact(self, payload):
        """Gives what of a compiled variant to store on disk; backends that cache implement it.

        Parameters
        ----------
        payload : object
            The compiled variant's payload.

        Returns
        -------
        object
            Picklable data from which ``load_variant`` rebuilds the payload in
            another process.
        """
        raise NotImplementedError

    def load_variant(self, ir_func, artifact, effective_args):
        """Rebuilds a variant's payload from what ``variant_artifact`` stored.

        Parameters
        ----------
        ir_func : tack.lang.ir.IRFunction
            The variant's IR.
        artifact : object
            What ``variant_artifact`` stored.
        effective_args : tuple
            The call's arguments, for what the payload holds per process rather
            than on disk: the GPU backends' scalar pack buffers. CPU and Metal
            ignore them.

        Returns
        -------
        object
            The payload.
        """
        raise NotImplementedError

    def reduce_array(self, array, op: str) -> float:
        """Reduces an array on the device; called only when ``supports_device_reductions`` is true.

        Parameters
        ----------
        array : tack.Array
            The array.
        op : str
            ``'sum'``, ``'min'`` or ``'max'``.

        Returns
        -------
        float
            The reduction.
        """
        raise NotImplementedError(
            f"{self.label} backend does not implement device reductions")

    def texture_in_hardware(self, shape_3d) -> bool:
        """Says whether texture units sample a ``Texture3D`` of an extent.

        ``Texture3D`` asks when choosing its storage, and backends whose answer
        varies by device or extent ask again when preparing a variant, so a
        texture always holds the storage its compiled kernel binds.

        Parameters
        ----------
        shape_3d : tuple of (int, int, int)
            The texture's ``(W, H, D)``.

        Returns
        -------
        bool
            ``True`` for a texture image; ``False`` for a private array the
            generated code interpolates in software, as on the CPU.
        """
        return False

    def create_texture_image(self, shape_3d):
        """Allocates a single-channel f32 3D texture image.

        It is called only when ``texture_in_hardware()`` is true.

        Parameters
        ----------
        shape_3d : tuple of (int, int, int)
            The texture's ``(W, H, D)``.

        Returns
        -------
        object
            An image one ``Texture3D`` owns: its ``upload(array)`` copies the
            array into it, and it frees the device objects when collected.
        """
        raise NotImplementedError(
            f"{self.label} backend has no hardware textures")
