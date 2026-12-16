# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The device-memory plan's steps 1-3 (#469): the public accounting
(`tack.memory_info`, `memory_peak`, `reset_peak_memory`), copies of an array on
other devices (`Array.on`, stamped with the allocation's revision, `to_device`
from a current copy, `touch`), and `tack.run_on`, which runs launches on one
device and reads other devices' arrays through their copies. A second device is
a CPU backend of another memory domain, as test_devices simulates one."""

import threading

import numpy as np
import pytest

import tack
from tack.algorithms import exclusive_scan
from tack.lang.array import COPY_REMEDY
from tack.runtime import dispatch
from tack.runtime.cpu import CPUBackend

pytestmark = pytest.mark.quick


class _SecondCPU(CPUBackend):
    """A CPU backend posing as another device: its arrays are not the default's."""

    display_name = "second device"

    @property
    def memory_domain(self):
        return ("cpu", 1)


@pytest.fixture
def cpu():
    tack.set_default_device("cpu")
    yield tack.device("cpu")
    tack.set_default_device("cpu")


@pytest.fixture
def other(cpu):
    return dispatch.as_device(_SecondCPU())


@tack.kernel
def _double(x, out):
    for i in range(out.shape[0]):
        out[i] = 2.0 * x[i]


@tack.device_class
class _Holder:
    def __init__(self, values):
        self.values = values


@tack.kernel
def _plus_one(holder: _Holder, out):
    for i in range(out.shape[0]):
        out[i] = holder.values[i] + 1.0


# -- accounting --------------------------------------------------------------

def test_memory_info_counts_live_arrays_and_their_peak(cpu):
    tack.reset_peak_memory()
    start = tack.memory_info()
    a = tack.zeros(1000, tack.f32)
    b = tack.zeros(250, tack.f64)
    info = tack.memory_info()
    assert info.live - start.live == 6000 and info.peak >= info.live
    assert info.copies == 0 and info.cached == 0 and info.integrated is False
    assert info.device_total is None or info.device_total > 0
    del a, b
    assert tack.memory_info().live == start.live
    assert tack.memory_info().peak - start.live >= 6000
    assert tack.reset_peak_memory() == tack.memory_info().live


def test_memory_peak_measures_its_block_and_nests(cpu):
    held = tack.zeros(500, tack.f32)
    with tack.memory_peak() as outer:
        a = tack.zeros(1000, tack.f32)
        with tack.memory_peak() as inner:
            b = tack.zeros(100, tack.f32)
            del b
        del a
    assert inner.bytes == 400 and outer.bytes == 4400       # a and b at once
    assert held.size == 500


# -- copies ------------------------------------------------------------------

def test_on_its_own_device_reads_the_array_itself_read_only(cpu):
    a = tack.array(np.arange(5, dtype=np.float32))
    r = a.on("cpu")
    assert r._buffer is a._buffer and not r._writable and a._writable
    assert a.on(cpu) is r                               # kept, for the fast path
    with pytest.raises(RuntimeError, match="reads another array"):
        r.fill(1.0)
    with pytest.raises(ValueError, match="reads another array"):
        _double(a, r)


def test_on_another_device_reads_a_counted_copy_made_again_after_a_write(cpu, other):
    a = tack.array(np.arange(10, dtype=np.float32))
    before = tack.memory_info(other)
    c = a.on(other)
    assert c.device == other and not c._writable
    assert np.array_equal(c.numpy(), np.arange(10))
    info = tack.memory_info(other)
    assert info.copies - before.copies == 40 and info.live - before.live == 40
    assert a.on(other) is c                             # current: the same array
    tack.copyto(a, tack.array(np.full(10, 7.0, np.float32)))
    d = a.on(other)
    assert d is not c and np.all(d.numpy() == 7.0)
    assert np.array_equal(c.numpy(), np.arange(10))     # a snapshot keeps its values
    _double(tack.array(np.ones(10, np.float32)), a)     # a kernel's store counts too
    assert np.all(a.on(other).numpy() == 2.0)
    del c, d, a
    assert tack.memory_info(other).copies == before.copies


def test_a_views_copy_is_its_whole_allocations(cpu, other):
    a = tack.array(np.arange(12, dtype=np.float32))
    v, w = a[2:5], a[6:9]
    assert np.array_equal(v.on(other).numpy(), [2, 3, 4])
    assert np.array_equal(w.on(other).numpy(), [6, 7, 8])
    assert tack.memory_info(other).copies == 48         # one copy of the twelve
    tack.copyto(w, tack.array(np.zeros(3, np.float32)))
    assert np.array_equal(v.on(other).numpy(), [2, 3, 4])   # made again, whole
    assert np.array_equal(w.on(other).numpy(), [0, 0, 0])


def test_vector_matrix_and_soa_arrays_keep_their_elements(cpu, other):
    v = tack.array(np.arange(12, dtype=np.float32).reshape(4, 3), tack.vec3())
    m = tack.array(np.arange(16, dtype=np.float32).reshape(4, 2, 2), tack.mat2())
    s = tack.soa(*(tack.array(np.arange(4, dtype=np.float32) + k) for k in range(3)))
    for a in (v, m, s):
        c = a.on(other)
        assert c.dtype == a.dtype and c.shape == a.shape and c.layout == a.layout
        assert np.array_equal(c.numpy(), a.numpy())


def test_to_device_copies_a_current_copy_on_the_device(cpu, other, monkeypatch):
    a = tack.array(np.arange(6, dtype=np.float32))
    a.on(other)
    # Host reads of a's values, the path to_device takes without a current copy
    # (a CPU array's _host_values reads its memory without to_numpy). Only a's:
    # in debug mode every launch also reads its errors array.
    reads = []
    real = type(a)._host_values
    monkeypatch.setattr(type(a), "_host_values",
                        lambda self: (self._buffer is a._buffer and reads.append(1), real(self))[1])
    moved = a.to_device(other)
    assert moved._writable and moved.device == other and not reads
    assert np.array_equal(moved.numpy(), np.arange(6))
    tack.copyto(moved, tack.array(np.zeros(6, np.float32), device=other))
    assert np.array_equal(a.on(other).numpy(), np.arange(6))  # independent of the copy


def test_touch_makes_copies_stale(cpu, other):
    host = np.arange(4, dtype=np.float32)
    a = tack.array_from_ptr(host, (4,), tack.f32, writable=True)
    c = a.on(other)
    host[:] = 9.0                                       # a write Tack does not see
    assert a.on(other) is c
    a.touch()
    assert np.all(a.on(other).numpy() == 9.0)


# -- run_on ------------------------------------------------------------------

def test_run_on_reads_other_devices_arrays_through_copies(cpu, other):
    src = tack.array(np.arange(8, dtype=np.float32), device=other)
    out = tack.empty(8, tack.f32)
    with pytest.raises(ValueError, match="two devices"):
        _double(src, out)                               # outside: as before
    with tack.run_on("cpu") as device:
        assert device == cpu
        _double(src, out)
        _double(src, out)
    assert np.array_equal(out.numpy(), 2 * np.arange(8))
    assert src.on(cpu) is src.on(cpu)                   # one array a call: the fast path


def test_run_on_refuses_a_store_to_another_devices_array(cpu, other):
    src = tack.array(np.arange(8, dtype=np.float32), device=other)
    with tack.run_on("cpu"), pytest.raises(ValueError) as caught:
        _double(tack.zeros(8, tack.f32), src)
    assert COPY_REMEDY in str(caught.value)


def test_run_on_reads_a_device_class_s_arrays_through_copies(cpu, other):
    src = tack.array(np.arange(6, dtype=np.float32), device=other)
    out = tack.empty(6, tack.f32)
    with tack.run_on("cpu"):
        for _ in range(2):                              # the slow path, then the fast
            _plus_one(_Holder(src), out)
    assert np.array_equal(out.numpy(), np.arange(6) + 1)


def test_run_on_makes_new_arrays_on_its_device_and_runs_library_code_there(cpu, other):
    values = tack.array(np.ones(5, np.int32), device=other)
    with tack.run_on("cpu"):
        with other:                                     # run_on stays the default
            made = tack.empty(3, tack.f32)
        explicit = tack.empty(3, tack.f32, device=other)
        sums = tack.empty(5, tack.i32)
        total = exclusive_scan(values, sums, 5)
    assert made.device == cpu and explicit.device == other
    assert total == 5 and np.array_equal(sums.numpy(), np.arange(5))


def test_run_on_nests_and_is_per_thread(cpu, other):
    seen = {}

    def elsewhere():
        seen["thread"] = dispatch.get_backend()

    with tack.run_on(other):
        with tack.run_on("cpu"):
            assert dispatch.get_backend() is cpu._backend
        assert dispatch.get_backend() is other._backend
        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join()
    assert seen["thread"] is cpu._backend and dispatch.running_on() is None
