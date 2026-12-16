# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Spilling device arrays to host memory, the device-memory plan's steps 4 to 6
(#387, `tack.runtime.residency`): arrays spilled when an allocation fails or
would pass a budget, least recently used first, read and written on the host
while spilled, restored by a launch, never spilled while an operation uses
them or once handed out, and counted in `tack.memory_info`.

Every test runs on a stand-in device, a CPU backend whose "device memory" is
NumPy arrays under a capacity of its own, so running out is exercised
anywhere, and on each CUDA, HIP and Level Zero device the machine has, which
the budget makes spill."""

import threading

import numpy as np
import pytest

import tack
from tack.lang.array import NumpyBuffer
from tack.runtime import dispatch, memory_stats, residency
from tack.runtime.backend import DeviceMemoryError
from tack.runtime.cpu import CPUBackend

pytestmark = pytest.mark.quick

N = 1 << 12                     # elements of each test array
NB = N * 4                      # its bytes (f32)


class _FakeStorage(NumpyBuffer):
    """A NumPy buffer whose array is its "device memory": `_new_memory` makes
    one within the backend's capacity, `_free_memory` gives it back."""

    def __init__(self, backend, numpy_dtype, shape):
        self._backend = backend
        self._numpy_dtype = np.dtype(numpy_dtype)
        self._shape = tuple(shape)
        self._nbytes = int(np.prod(shape)) * self._numpy_dtype.itemsize
        self._device_ptr = self._new_memory()

    @property
    def _data(self):
        root = getattr(self, "_root", self)
        data = root._device_ptr                     # restores a spilled root
        if root is self:
            return data
        return data.reshape(-1)[self._start:self._start + self._nbytes // data.itemsize]

    def _new_memory(self):
        backend = self._backend
        if backend.used + self._nbytes > backend.capacity:
            raise DeviceMemoryError(f"the stand-in device is out of memory for "
                                    f"{self._nbytes} bytes")
        backend.used += self._nbytes
        return np.empty(self._shape, self._numpy_dtype)

    def _free_memory(self, ptr):
        self._backend.used -= ptr.nbytes

    @property
    def nbytes(self):
        return self._nbytes

    def fill(self, value):
        self.fill_bytes(np.array(value, self._numpy_dtype).tobytes())

    def fill_bytes(self, pattern):
        target = self._data.reshape(-1).view(np.uint8)
        target[...] = np.resize(np.frombuffer(bytes(pattern), np.uint8), target.size)
        return True

    def share(self):
        self._shared = True

    def __del__(self):
        ptr = self._owned_pointer()
        if ptr is not None:
            self._free_memory(ptr)


class _FakeBuffer(residency.Resident, _FakeStorage):
    pass


class _SpillingCPU(CPUBackend):
    # A CPU kernel's variant records the arrays it stores to as a GPU's does
    # (`KernelVariant.written_arrays`); this backend finds the variant to tell
    # `residency.Launching`, as `GPUBackend.execute` reads them off the variant.
    """A CPU backend posing as a GPU with ``capacity`` bytes of memory of its own."""

    display_name = "stand-in device"
    spills = True

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.used = 0
        residency.init_residency(self)

    @property
    def memory_domain(self):
        return ("cpu", "stand-in")

    def allocate_array(self, dtype, shape, exportable=False):
        return _FakeBuffer(self, dtype.numpy_dtype, shape)

    def device_memory(self):
        return self.capacity - self.used, self.capacity

    def execute(self, kernel, args, kwargs):
        stores = _STORES.get(kernel.name)
        written = [a for k, a in enumerate(args) if hasattr(a, "_buffer")
                   and (stores is None or k in stores)]
        with residency.Launching(self, args, written):
            return super().execute(kernel, args, kwargs)


#: The arguments each test kernel stores to, by position (the stand-in's
#: `written`; a kernel not listed may store to any).
_STORES = {"_add": (2,), "_add_into": (2,), "_scale": (0,)}


def _gpus():
    found = []
    for name in ("cuda", "hip", "level_zero"):
        try:
            device = tack.device(name)
        except Exception:
            continue
        if residency.spills(dispatch.backend_of(device)):
            found.append(name)
    return found


_BASE = {}


@pytest.fixture(params=["stand-in", *_gpus()])
def device(request):
    """A device that spills, with room for 64 test arrays, no budget, and its
    counts reset; the default device while the test runs. On a GPU, the arrays
    other tests left are spilled first, so the test's own are the ones it
    spills, and `_spilled` counts from what they hold."""
    import gc

    if request.param == "stand-in":
        dev = dispatch.as_device(_SpillingCPU(64 * NB))
    else:
        dev = tack.device(request.param)
        gc.collect()
        residency.spill(dispatch.backend_of(dev), 1 << 62)
    previous = dispatch.get_backend()
    tack.set_default_device(dev)
    tack.set_memory_budget(None, dev)
    tack.reset_peak_memory(dev)
    _BASE[dev] = tack.memory_info(dev).spilled
    try:
        yield dev
    finally:
        tack.set_memory_budget(None, dev)
        tack.set_default_device(dispatch.as_device(previous))


@tack.kernel
def _add(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + b[i]


@tack.kernel
def _scale(a, s: float):
    for i in range(a.shape[0]):
        a[i] = a[i] * s


def _values(k):
    return np.arange(N, dtype=np.float32) + 1000.0 * k


def _arrays(device, count, start=0):
    return [tack.array(_values(start + k), device=device) for k in range(count)]


def _root(array):
    buffer = array._buffer
    return buffer.__dict__.get("_root", buffer)


def _spilled(device):
    """Bytes the test's own arrays have spilled on ``device``."""
    return tack.memory_info(device).spilled - _BASE.get(device, 0)


def _budget_for(device, count):
    """A budget with room for ``count`` more test arrays than are live now."""
    return tack.set_memory_budget(tack.memory_info(device).live + count * NB, device)


def test_a_budget_spills_the_least_recently_used_and_host_reads_leave_them_spilled(device):
    _budget_for(device, 3)
    arrays = _arrays(device, 4)
    info = tack.memory_info(device)
    assert _root(arrays[0])._spilled and not any(_root(a)._spilled for a in arrays[1:])
    assert _spilled(device) == NB and info.spills == 1 and info.over_budget == 0
    for k, a in enumerate(arrays):
        np.testing.assert_array_equal(a.numpy(), _values(k))
    assert a[5] == _values(3)[5] and arrays[0][7] == _values(0)[7]
    assert _root(arrays[0])._spilled and tack.memory_info(device).restores == 0


def test_a_launch_restores_its_spilled_arguments(device):
    _budget_for(device, 3)
    a, b, c, d = _arrays(device, 4)
    assert _root(a)._spilled
    out = tack.empty(N, device=device)          # spills b
    assert _root(b)._spilled
    _add(a, b, out)
    np.testing.assert_array_equal(out.numpy(), _values(0) + _values(1))
    info = tack.memory_info(device)
    assert info.restores == 2 and not _root(a)._spilled and not _root(b)._spilled
    assert info.live <= info.budget


def test_host_writes_to_a_spilled_array_reach_the_next_launch(device):
    _budget_for(device, 2)
    a, b, c = _arrays(device, 3)
    assert _root(a)._spilled
    tack.copyto(a, np.full(N, 3.0, np.float32))
    assert _root(a)._spilled
    np.testing.assert_array_equal(a.numpy(), 3.0)
    _scale(a, 2.0)
    np.testing.assert_array_equal(a.numpy(), 6.0)
    a.fill(1.5)
    np.testing.assert_array_equal(a.numpy(), 1.5)


def test_a_launch_that_writes_a_restored_array_is_kept_when_it_spills_again(device):
    _budget_for(device, 2)
    a, b, c = _arrays(device, 3)
    _scale(a, 2.0)                              # restores a, spills b
    assert not _root(a)._spilled
    _scale(b, 3.0)                              # restores b, spills the least recent
    _scale(c, 1.0)
    tack.empty(N, device=device)
    tack.empty(N, device=device)
    assert _root(a)._spilled
    np.testing.assert_array_equal(a.numpy(), 2.0 * _values(0))
    np.testing.assert_array_equal(b.numpy(), 3.0 * _values(1))


def test_an_unchanged_restored_array_spills_again_without_a_copy(device):
    _budget_for(device, 2)
    a, b, c = _arrays(device, 3)
    host = _root(a)._host
    out = tack.empty(N, device=device)
    _add(a, a, out)                             # reads a: restored, not written
    assert not _root(a)._spilled and _root(a)._host is host
    tack.empty(N, device=device)
    tack.empty(N, device=device)
    assert _root(a)._spilled and _root(a)._host is host
    np.testing.assert_array_equal(a.numpy(), _values(0))


def test_views_follow_their_spilled_root(device):
    _budget_for(device, 3)
    a = tack.array(_values(0), device=device)
    view = a[100:200]
    _arrays(device, 3, start=1)
    assert _root(a)._spilled
    np.testing.assert_array_equal(view.numpy(), _values(0)[100:200])
    assert view[3] == _values(0)[103]
    _scale(view, 2.0)
    assert not _root(a)._spilled
    expected = _values(0)
    expected[100:200] *= 2.0
    np.testing.assert_array_equal(a.numpy(), expected)


def test_an_operation_s_arrays_are_not_spilled_by_its_own_restores(device):
    _budget_for(device, 3)
    a, b, out = _arrays(device, 3)
    _arrays(device, 3, start=3)                 # a, b and out spilled
    assert _root(a)._spilled and _root(b)._spilled and _root(out)._spilled
    _add(a, b, out)
    np.testing.assert_array_equal(out.numpy(), _values(0) + _values(1))


def test_a_reduction_reads_a_spilled_array(device):
    _budget_for(device, 1)
    a, b = _arrays(device, 2)
    assert _root(a)._spilled
    assert a.sum() == pytest.approx(float(_values(0).astype(np.float64).sum()), rel=1e-6)
    assert a.max() == _values(0).max()


def test_shared_memory_is_restored_and_never_spilled_again(device):
    _budget_for(device, 1)
    a, b = _arrays(device, 2)
    assert _root(a)._spilled
    a._buffer.share()
    assert not _root(a)._spilled and _root(a)._spiller is None
    _arrays(device, 3, start=2)
    assert not _root(a)._spilled
    np.testing.assert_array_equal(a.numpy(), _values(0))


def test_past_a_budget_nothing_can_meet_the_allocation_is_made_and_reported(device):
    _budget_for(device, 1)
    a, b = _arrays(device, 2)
    assert _root(a)._spilled
    out = tack.empty(N, device=device)
    _add(a, b, out)                             # three arrays pinned, room for one
    np.testing.assert_array_equal(out.numpy(), _values(0) + _values(1))
    assert tack.memory_info(device).over_budget >= 1


def test_reset_peak_memory_zeroes_the_counts(device):
    _budget_for(device, 1)
    arrays = _arrays(device, 2)
    assert tack.memory_info(device).spills == 1
    tack.reset_peak_memory(device)
    info = tack.memory_info(device)
    assert info.spills == info.restores == info.over_budget == 0 and _spilled(device) == NB


def test_dropping_a_spilled_array_gives_back_its_count(device):
    _budget_for(device, 1)
    a, b = _arrays(device, 2)
    assert _spilled(device) == NB
    del a
    import gc
    gc.collect()
    assert _spilled(device) == 0


def test_concurrent_launches_and_allocations_under_a_budget(device):
    _budget_for(device, 6)
    errors = []
    together = threading.Barrier(4)     # all twelve arrays live at once: past the budget

    def work(k):
        try:
            a, b = _arrays(device, 2, start=2 * k)
            out = tack.empty(N, device=device)
            together.wait(timeout=60)
            for _ in range(10):
                _add(a, b, out)
                tack.empty(N, device=device)
            np.testing.assert_array_equal(out.numpy(), _values(2 * k) + _values(2 * k + 1))
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[0]
    assert tack.memory_info(device).spills > 0


# ── The stand-in device: running out, without a budget ────────────────────

@pytest.fixture
def small():
    """A stand-in device with room for four test arrays."""
    dev = dispatch.as_device(_SpillingCPU(4 * NB))
    previous = dispatch.get_backend()
    tack.set_default_device(dev)
    try:
        yield dev
    finally:
        tack.set_default_device(dispatch.as_device(previous))


def test_running_out_spills_until_the_allocation_fits(small):
    arrays = _arrays(small, 6)
    assert tack.memory_info(small).spilled == 2 * NB
    assert _root(arrays[0])._spilled and _root(arrays[1])._spilled
    for k, a in enumerate(arrays):
        np.testing.assert_array_equal(a.numpy(), _values(k))


@tack.kernel
def _add_into(a, b, out):
    for i in range(a.shape[0]):
        out[i] = a[i] + b[i]


def test_an_operation_that_cannot_fit_raises_and_loses_nothing(small):
    a, b, c, d = _arrays(small, 4)
    big = tack.array(np.ones(3 * N, np.float32), device=small)     # spills a, b, c
    with pytest.raises(DeviceMemoryError):
        _add_into(a, b, big)                    # 5 arrays' worth pinned, room for 4
    _add(a, b, c)
    np.testing.assert_array_equal(c.numpy(), _values(0) + _values(1))
    np.testing.assert_array_equal(big.numpy(), 1.0)


def test_copies_of_other_devices_arrays_spill_first(small):
    x = tack.array(_values(9), device="cpu")
    copy = x.on(small)                          # a copy on the stand-in device
    a, b, c = _arrays(small, 3)
    tack.empty(N, device=small)
    assert _root(copy)._spilled and not _root(a)._spilled
    np.testing.assert_array_equal(copy.numpy(), _values(9))


def test_without_spilling_running_out_raises(small, monkeypatch):
    monkeypatch.setattr(residency, "_SPILL_OFF", True)
    arrays = _arrays(small, 4)
    with pytest.raises(DeviceMemoryError):
        tack.empty(N, device=small)


# ── Devices that do not spill ─────────────────────────────────────────────

def test_the_cpu_does_not_spill_but_reports_a_budget():
    cpu = tack.device("cpu")
    assert not residency.spills(dispatch.backend_of(cpu))
    try:
        budget = _budget_for(cpu, 1)
        tack.reset_peak_memory(cpu)
        a, b = _arrays(cpu, 2)
        info = tack.memory_info(cpu)
        assert info.budget == budget and info.over_budget >= 1 and info.spilled == 0
    finally:
        tack.set_memory_budget(None, cpu)


def test_a_budget_is_bytes_or_a_fraction_of_free_memory(small):
    assert tack.set_memory_budget(0.5, small) == 2 * NB
    assert tack.memory_info(small).budget == 2 * NB
    assert tack.set_memory_budget(None, small) is None
    for bad in (0.0, 1.5, -1):
        with pytest.raises(ValueError):
            tack.set_memory_budget(bad, small)
    if tack.memory_info("cpu").device_free is None:
        with pytest.raises(ValueError):
            tack.set_memory_budget(0.5, "cpu")  # no free memory to take a fraction of


def test_setting_a_budget_below_what_is_live_spills_at_once(small):
    arrays = _arrays(small, 3)
    tack.set_memory_budget(NB, small)
    assert tack.memory_info(small).spilled == 2 * NB
    for k, a in enumerate(arrays):
        np.testing.assert_array_equal(a.numpy(), _values(k))


def test_counts_stay_balanced(small):
    arrays = _arrays(small, 6)
    _add(arrays[0], arrays[1], arrays[2])
    del arrays
    import gc
    gc.collect()
    info = tack.memory_info(small)
    assert info.live == 0 and info.spilled == 0
    assert dispatch.backend_of(small).used == 0
    assert memory_stats._count_of(dispatch.backend_of(small)).copies == 0
