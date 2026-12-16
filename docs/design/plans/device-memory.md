# Device memory: copies on other devices, accounting and spilling

**Status: steps 1-6 done, step 7 under way** ([Progress](#progress)). Issues [#469](https://github.com/Kitware/tack/issues/469)
and [#387](https://github.com/Kitware/tack/issues/387), 2026-12-05. This plan
replaces the wiki's
[Device memory plan](https://github.com/Kitware/tack/wiki/Device-memory-plan)
(2026-11-08). It answers Jeff Lee's review of that plan on #387, and recasts its
spilling as one case of #469's copies. Revised 2026-12-07 for Jeff's review of
this page ([Reviews](#reviews)). Related:
[#451](https://github.com/Kitware/tack/issues/451), the case that needs copies.

## Summary

Today an array lives on one device. Using it from another means `to_device`, a
new array that nothing tracks. When a GPU runs out of memory, the allocation
fails after one retry.

This plan gives each allocation optional **copies** on other devices, each
stamped with the revision it copied, the way Viskores' `ArrayHandle` keeps a
buffer per device. A copy is current while its stamp matches the array's
revision. A write makes every other copy stale at no cost, since Tack already
counts writes. Three things follow from that one model:

- **Read access from another device.** `a.on("cpu")` is a read-only array over
  the CPU copy, made on first use. A launch can run on a device that is not the
  arrays' home and take their copies. This is what #451 needs: finishing a GPU
  advection run's last few particles on the CPU, without a second dataset and a
  second locator.
- **Spilling (#387) is dropping a device copy.** Under memory pressure, Tack
  frees the device memory of an array whose host copy is current, first making
  that copy if it has to. Restoring copies it back and keeps the host copy, which
  is still current, instead of freeing it.
- **Unified memory falls out.** On Metal, the CPU "copy" is the same memory: an
  alias that only waits for queued launches. On integrated GPUs, spilling is off,
  as Jeff's review asked.

Accounting stays the one design #462 merged (`runtime/memory_stats`, the cut
filters' plan's D1), made public and extended to copies, caches and spills.

## What changed since the wiki plan

- **The accounting's first step is merged** (#462, 2026-11-19). Every array Tack
  allocates is counted per device where `_allocate` and `_empty_for_mpi` make
  it, with a peak and `reset_peak`, on every backend Warp included. The count is
  private.
- **Array views are merged** (#393). `a[i:j]` is a buffer of a subclass of its
  root's class (`_View`, `lang/array.py`) whose `_device_ptr` is the root's
  pointer plus an offset, **copied when the view is made**. Moving the root's
  memory would leave every view pointing at freed memory. The wiki plan said
  "check when views merge"; [D5](#d5-a-view-reads-its-roots-pointer-at-use)
  decides it.
- **#469** proposed copies, and said the plan should cover both.
- **Jeff's review** on #387 (2026-11-12). Each point is answered below; the
  table under [Reviews](#reviews) maps them.

## What happens today

- **Allocation.** Every array's storage comes from `tack.empty`, through
  `_allocate` (`lang/array.py`). Every GPU backend raises `DeviceMemoryError`
  when an allocation runs out. `_allocate` then collects Python's garbage, waits
  for the device so deferred frees complete, empties the backend's cache
  (`release_memory`: HIP's buffer cache, Metal's pool), and tries once more. If
  that fails, the error reaches the caller, usually from a temporary deep inside
  a filter.
- **Counting.** `memory_stats` counts the bytes each array asked for
  (`DeviceBuffer.nbytes`) while its buffer lives. It does not count memory from
  outside (`wrap_ptr`, `array_from_ptr`, imports without a copy), a block while
  it waits in a cache, the scalar packs, or hardware texture images. A view is
  counted once, with its root.
- **Revisions.** `DeviceBuffer.version` counts every write Tack makes: host
  writes (`Array._check_writable`) and every launch that may store to the array
  (`check_writable_arrays`). Views share their root's count.
  `tack.arrays._revision` turns it into a token, which a `CellLocator` records to
  know it is stale.
- **Choosing the device.** `dispatch.launch_backend` runs a launch on the default
  device if it can address every array, else on the arrays' device. Two memory
  domains raise `ValueError`. `with device:` changes the default, but the arrays
  still win: inside `with tack.device("cpu")`, a kernel given CUDA arrays runs on
  CUDA. Library code relies on this: `on_inputs_device`, and in tack-dataset's
  source 24 `with device:` blocks, 87 counting every `with` that sets a device
  (22 `with piece.device:`, 16 `with blocks.device(g):`, and others such as
  `with self.device:`), in 27 files (main at `d3d478af`, 2026-12-07).
- **Where pointers are read.** On CUDA, HIP and Level Zero, a launch reads each
  array's `buffer.device_ptr`. So do native reductions, texture uploads and
  device-to-device copies; the buffers' own methods (`from_numpy`, `to_numpy`,
  `read_range`, `fill_bytes`) read `_device_ptr`. Every operation is queued in
  order on one stream (CUDA, HIP) or one in-order command list (Level Zero) per
  device.
- **Memory Tack cannot move:** arrays wrapping someone else's pointer
  (`wrap_ptr`, DLPack imports), memory handed out (DLPack export,
  `export_memory`, `share()`, VTK's `copy=False`), MPI buffers
  (`allocate_mpi_array`), the scalar packs, and texture images.
- **Derived data** (faces, edges, point links, locators, cell geometry) stays on
  the device as long as its dataset lives.

## Decisions

### D1. Copies belong to the allocation, stamped with its revision

Each root buffer (an allocation, not a view) may hold copies of its contents on
other memory domains: a small table from memory domain to `(buffer, stamp)`. A
copy is **current** when its stamp equals the root's `version`. Writes do no work
for copies: the count they already bump makes the others stale.

- **The home buffer** is the one buffer writes go to. It is the allocation on
  the array's device, except while the array is spilled: then its host buffer is
  the home, and it has no device buffer at all, until a restore makes the device
  buffer the home again (D7). There is always exactly one home.
- **Copies are read-only.** A write goes to the home buffer, as today. Nothing
  writes through a copy, so there is never more than one buffer to reconcile.
- **A copy is made on first use and refreshed when stale.** Refreshing copies
  the whole allocation again. Tracking dirty ranges is not worth it yet.
- **A view reads its root's copy** at its own offset, so views need no table of
  their own. Copies are per root, so a view's copy is the whole root's, and a
  write through any view makes every view's copy stale.
- **What has no copies:** the memory Tack cannot move (above). An array that
  wraps outside memory may still have copies made *of* it on other devices.
  Writes Tack does not see (through DLPack, `wrap_ptr`, `export_memory`) leave
  copies stale without bumping the count, as they already leave locators. The
  docs say so; `Array.touch()` (bump the count by hand) is offered for callers
  who write that way.

**Per root, not per view: AMR boxes.** An AMR hierarchy keeps each field in one
array per device, all its levels in order, and each box's values are a view of
it (`amr.in_device_buffers`, #458; the marks are laid out the same way). So
`on("cpu")` of one box copies the field of every box on that device, and a write
to any box makes every box's copy stale. That is accepted:

- The uses that read boxes on another device read all of them, as #451's
  advection through a hierarchy would. One copy of the whole array is one
  transfer, where copies per box would be one per box.
- Writes to a hierarchy's fields are passes over many boxes at once (ghost
  cells, `average_down`, a filter's output), which make every box stale anyway.
- The revision is the root's (`DeviceBuffer.version`, shared by its views), so
  copies per view would still go stale on a write to any box. Avoiding that needs
  a revision per range, which is the dirty-range tracking ruled out above.
- One box alone on the CPU is `box.to_device("cpu")`, as today: it copies only
  the box's stretch.

Spilling is per root too (D5): a launch over one box restores the whole array,
and the array must fit on the device (D7's limits).

*Recommended.*

### D2. Read access: `Array.on(device)`

`a.on(device)` always returns a read-only `Array` on `device`, over the current
copy, made or refreshed first. It holds the buffer it reads, so a later write or
restore never frees memory under it. Read-only arrays and their checks exist
already (`array_from_ptr`'s default): a kernel that may store to one raises.

- **Where `device` can address `a`'s home** (it is `a`'s device, or shares its
  memory domain, or is the CPU for a Metal array, D4), the result is a read-only array over
  the home buffer itself, as `to_device` returns `a` itself there. It is not `a`:
  `a` stays writable, while code given `a.on(d)` is refused a write whatever `d`
  is, not only when `d` is another device. The view costs an `Array` object, no
  copy.
- **After a later write**, an `on` array's values are unspecified: a copy keeps
  the values it copied, like a snapshot, and a read-only array over the home
  sees the write. Call `on` again after writing. Memory safety holds either way.
- `to_device` keeps its meaning (an independent, writable array), but makes it
  from a current copy when there is one, saving the transfer.
- A `SoaArray` takes `on` per component, as it takes `to_device`.

The name is open. `on` reads well at call sites (`positions.on("cpu")`) and
does not suggest the copy is independent, which `copy_to` would.

*Recommended.*

### D3. A launch on a device that is not the arrays' home: opt in

Copies should not change where existing code runs. Library code relies on the
arrays winning over the default device ([What happens today](#what-happens-today)),
so making `with device:` pick the device and copy the arrays would change the 87
blocks in tack-dataset that set a device, at once. So the new behaviour is opt-in:

```python
with tack.run_on("cpu"):
    advect(data, particles, steps)
```

Inside `tack.run_on(device)`, every launch runs on `device`. An array it cannot
address is bound through its copy there (D1), made or refreshed as needed,
including arrays a device class holds: template expansion substitutes copies
where it now raises (`check_devices`). Arrays the launch may store to must be
addressable on `device`, since copies are read-only; anything else raises the
read-only error with a remedy (`to_device` the outputs). New arrays inside the
block are made on `device`, as under `with device:`.

For #451 that is: the mesh, velocity and locator stay on the GPU and are read
through CPU copies; the few particles' state is moved with `to_device`.

Considered:
- **`with device:` picks the device.** Simpler, but a silent change to library
  code that relies on the arrays winning.
- **Copies by argument only** (`kernel(a.on("cpu"), ...)`). Needs nothing new in
  dispatch, but cannot reach the arrays inside a dataset or a locator, which is
  the point of #451.

*Recommended: `tack.run_on`.*

### D4. Unified memory: alias on Metal, real copies elsewhere for now

- **Metal.** A Metal buffer is host memory. Its CPU copy is a CPU buffer over the
  same memory (`MetalBuffer`'s contents), always current, made once. Reading it
  waits for the queued launches that may write it, as every `MetalBuffer` host
  access already does. Spilling is off.
- **Integrated GPUs** (CUDA `CU_DEVICE_ATTRIBUTE_INTEGRATED`, such as the DGX
  Spark's GB10; HIP `hipDeviceAttributeIntegrated`, such as MI300A; Level Zero
  `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED`, Intel's integrated GPUs). Device memory
  is host memory there, so spilling only copies within the same RAM, and the
  driver's free memory is the system's. **Spilling is off** on them, as Jeff
  asked. Accounting still runs. Copies are real copies at first, which is
  correct everywhere. Aliasing them needs the host to address device
  allocations, which depends on the driver (pageable-memory access through the
  host's page tables on CUDA, `hipMalloc` on an APU, Level Zero's shared
  allocations). That is a later step, once measured on such a machine.
- **Discrete GPUs:** real copies, and spilling on.

*Recommended.*

### D5. A view reads its root's pointer at use

On CUDA, HIP and Level Zero, `_View` gets a `_device_ptr` property: the root's
current pointer plus the view's offset. The buffers' methods already read
`_device_ptr`, so they follow the root without change. Spilling and restoring
then work on roots alone, and every view sees the result.

Considered: **a root with live views is never spilled.** Simpler, but the AMR
level buffers (#458) are exactly that: one large root per field and device,
every level in order, viewed box by box, and they would never spill.

The cost is one attribute read and an add per view argument per launch. It is
measured with the fast path's other costs (D9).

*Recommended.*

### D6. Residency: one backend lock for everything that reads a device pointer

Jeff's review: the wiki plan kept a launch's arrays resident during `execute`
only. Native reductions, texture uploads, DLPack export and `share()` also read
`device_ptr` and then use it. If a spill runs between the read and the use
(another thread allocating, or an allocation inside the operation), the pointer
is freed.

The rule: **a buffer is resident and cannot be spilled from before its pointer
is read until the operation using it is queued.** Once queued, a later
spill's copy-out is queued after it, and the free is stream-ordered, so the
queued work completes against live memory.

Each of CUDA, HIP and Level Zero takes one backend lock (`_residency`, reentrant)
around reading pointers and queueing, in:

- `execute`, around binding arguments and `_launch`;
- native reductions;
- texture uploads;
- device-to-device copies and fills;
- DLPack export and `share()`, which also mark the buffer handed out, so never
  spillable again (as today's exclusions say).

**The lock alone does not protect an operation from itself.** It is reentrant,
so the thread holding it may spill: if restoring argument 3 of a launch
allocates, it could spill argument 1, whose pointer was already read. So each
root also keeps a **pin count**, and an operation:

1. pins the roots of all its arrays (a view pins its root);
2. restores every spilled one;
3. reads the pointers;
4. queues the work, and unpins.

Steps 1 to 4 run under the residency lock (below). A pin taken outside it would
leave a gap: another thread's spiller, holding the lock, could see the count at
0 and spill the root between the pin and the pointer read. Under the lock, a
spiller on another thread runs before step 1 or after step 4, never between.

The spiller skips any root whose pin count is above zero, whichever thread pinned
it. Pinning everything before restoring anything means no restore can spill
another argument, and restoring everything before reading any pointer means no
pointer is read before the last allocation. Counts nest, so an operation run
inside another before it queues (a restore's copy inside a launch) pins and
unpins without undoing the outer one's pins. If the pinned arrays do not fit
with everything else spilled, the restore fails with `DeviceMemoryError`, as
D7's limits say.

Spilling and restoring take the same lock. Level Zero already holds a
backend-wide reentrant `_launch_lock` over launches, reductions and copies; it
becomes the residency lock. CUDA and HIP hold a per-variant `dispatch_lock`,
which does not exclude a spill from another thread, so they gain the backend
lock. An uncontended reentrant lock costs 0.065 µs a `with` block (CPython
3.13, the M1 Max); D9 measures it in the fast path.

*Recommended.*

### D7. What spilling drops, and when

Spilling frees device memory on a discrete GPU. It drops, in order:

1. **device copies of arrays whose home is elsewhere** (made for `run_on` or
   `on`): nothing is lost;
2. **home device buffers whose host copy is current:** nothing to copy;
3. **the least recently used home device buffers:** copied to a host copy
   first, then freed.

Within each class, least recently used first. Each root keeps a counter its
backend advances on every use (each pointer read, each host access). The backend
keeps its spillable roots in a weak registry.

**When:**
- **Without a budget,** spilling runs when an allocation fails: in `_allocate`,
  after today's garbage collection and cache release, Tack spills until the
  allocation succeeds or nothing is left, and only then raises
  `DeviceMemoryError`.
- **With a budget** (D8), it runs before an allocation would take Tack's arrays
  past it.

**What is never spilled:** the memory Tack cannot move, and pinned roots: the
arrays of every operation being prepared, on any thread (D6's pin count).
Derived data is spilled like any other array, not dropped and recomputed (berk's
choice in the wiki plan).

**A spilled array:**
- The copy out is queued on Tack's stream (`cuMemcpyDtoHAsync`,
  `hipMemcpyDtoHAsync`, Level Zero's list), followed by a wait. (Jeff: the wiki
  plan's "a copy into pageable memory waits for the queued work" holds for the
  legacy default stream, not necessarily for Tack's.)
- **While spilled, the host buffer is the array's home** (D1), and it has no
  device buffer. So D1's rule holds: writes go to the home, never through a copy.
- Host reads (`numpy()`, `read_range`, `a[i]`) read the home, and leave the
  array spilled. Host writes write the home and bump the revision, and the array
  stays spilled.
- Only the device restores: a pointer read (D6) allocates (which may spill
  unpinned others), copies the host buffer in, and makes the device buffer the
  home again. The host buffer **stays as a current read copy**, stamped with
  the revision, until the next write makes it stale. This changes the wiki plan,
  which freed it.
- The host buffer is ordinary host memory, not pinned (berk's choice). `on("cpu")`
  of a spilled array is a read-only array over it, as over any home the CPU can
  address (D2). It holds the buffer, so the wiki plan's rule that a host copy is
  never handed out is no longer needed.

**Limits:** one operation's arrays must still fit on the device, as whole roots
(D1's AMR arrays). A buffer spilled and restored over and over is slow but
correct; the accounting counts spills and restores, so it shows.

*Recommended.*

### D8. The budget: Tack's arrays, in bytes or as a fraction

`tack.set_memory_budget(limit, device=None)` limits what **Tack's arrays** hold
on a device. `limit` is bytes, or a fraction in `(0, 1]` of the driver's free
memory at the call (Jeff's suggestion), turned into bytes then. `None` removes
it. The docs say plainly that the budget covers Tack's arrays only, not memory
PyTorch, VTK or another process holds on the same GPU: the driver's free memory
shows that, and the fraction is the way to leave room for it.

**Where spilling cannot keep Tack under the budget,** the allocation goes ahead
and is reported; it fails only if the device itself is out of memory. That is
one rule for every device:

- On a discrete GPU, spilling runs first (D7). If nothing unpinned is left to
  spill, the allocation is made past the budget.
- On Metal and integrated GPUs, where spilling is off (D4), and on the CPU,
  which has nowhere to spill to, every allocation past the budget is made at
  once.

Either way `memory_info` (D9) shows it: `budget`, and `over_budget`, the number
of allocations made past it since the last reset. A test that wants a hard limit
asserts on `peak` (or `memory_peak`) against it.

The reason: a budget asks Tack to use less, where it can. Making an allocation
fail that the device could satisfy would turn that request into a new error,
and a script that sets a budget for a discrete GPU should run unchanged on a
laptop.

Considered:
- **Raise past the budget** (a hard cap): `DeviceMemoryError` once spilling, if
  any, cannot make room. It would protect another library's share of a GPU, but
  it fails work the device has room for, and on Metal and integrated devices it
  fails at once, with nothing spilled first. It can be added later as
  `set_memory_budget(..., strict=True)` if a case needs it.
- **Refuse a budget where spilling is off.** A script that sets one would then
  fail on a laptop, over a setting that could only report there.

*Decided (2026-12-07): spill where it can, then allocate and report.*

### D9. Accounting: one design, public

The accounting is `memory_stats` (D1 of the cut filters' plan, merged in #462),
not a second one. This plan makes it public and adds what spilling needs:

| quantity | meaning |
|---|---|
| `live` | bytes of Tack's live arrays on the device: home buffers resident there, and copies made there. Not caches. |
| `peak` | the most `live` has been since the last reset |
| `copies` | the part of `live` that is copies of arrays whose home is another device |
| `cached` | bytes Tack's caches keep for reuse, reported separately (HIP's buffer cache, Metal's pool; on CUDA the pool's reserve beyond use) |
| `spilled` | bytes of this device's arrays that are spilled: their device memory freed, their home on the host (D7) |
| `spills`, `restores` | counts since the last reset |
| `budget`, `over_budget` | the budget (D8), or `None`, and the allocations made past it since the last reset |
| `device_free`, `device_total` | the driver's answer, where it has one |

Jeff asked whether `in_use` and `peak` include the caches: they do not. Tests
want live arrays only, so `live` and `peak` are those, and `cached` is reported
beside them.

The API:
- `tack.memory_info(device=None)`: these as a small named record.
- `tack.reset_peak_memory(device=None)`.
- A scope for one block's peak:

  ```python
  with tack.memory_peak() as peak:
      td.extract_surface(data)
  print(peak.bytes)
  ```

**Warp** (Jeff's question): counted already, since its `allocate_array` goes
through `_allocate`; no copies of Warp arrays and no spilling on Warp, whose
memory and stream are Warp's own.

**Cost on the warm path.** The fast path (`_fast_resolve`) gains, per array
argument: the residency check (one attribute test), the use counter, the pin
and unpin (D6: an increment and a decrement on the root), and under `run_on` the
copy lookup. Views add D5's pointer read. The target is no
measurable change outside `run_on`, measured with
`docs/design/specialization-and-caching.md`'s warm-call benchmark before and
after.

*Recommended.*

### D10. Debug mode checks copies and pointers

`tack.set_debug(True)` (Jeff's suggestion for testing "never a spilled pointer"):

- every pointer bound to a launch is checked against its buffer's resident
  pointer, so a launch on a spilled or freed pointer raises at once instead of
  computing garbage;
- every copy bound through `run_on` is checked current.

An `on` array is not checked when read: after a write it may be stale by
design (D2).

*Recommended.*

## Reviews

Jeff's review of the wiki plan, on #387:

| Review point | Where |
|---|---|
| Unified memory: spilling off on integrated devices, accounting on | [D4](#d4-unified-memory-alias-on-metal-real-copies-elsewhere-for-now) |
| One accounting, not two; the plan in `docs/design/plans/` | [D9](#d9-accounting-one-design-public); this page |
| Pinning must cover every `device_ptr` user, under the spilling lock | [D6](#d6-residency-one-backend-lock-for-everything-that-reads-a-device-pointer) |
| The spill copy queued on Tack's stream, then a wait | [D7](#d7-what-spilling-drops-and-when) |
| What `in_use` and `peak` count | [D9](#d9-accounting-one-design-public) |
| The budget versus other libraries | [D8](#d8-the-budget-tacks-arrays-in-bytes-or-as-a-fraction) |
| Warp in or out | [D9](#d9-accounting-one-design-public) |
| A debug check for spilled pointers | [D10](#d10-debug-mode-checks-copies-and-pointers) |

Jeff's review of this page, on #511:

| Review point | Where |
|---|---|
| The count of `with device:` blocks | [What happens today](#what-happens-today), [D3](#d3-a-launch-on-a-device-that-is-not-the-arrays-home-opt-in) |
| A spilled array's host writes went through a copy | [D1](#d1-copies-belong-to-the-allocation-stamped-with-its-revision): the home is the host buffer while spilled; [D7](#d7-what-spilling-drops-and-when) |
| A reentrant lock lets an operation spill its own arguments | [D6](#d6-residency-one-backend-lock-for-everything-that-reads-a-device-pointer): pin counts |
| A budget where spilling is off | [D8](#d8-the-budget-tacks-arrays-in-bytes-or-as-a-fraction): allocate and report |
| Copies per root: one AMR box copies every box | [D1](#d1-copies-belong-to-the-allocation-stamped-with-its-revision): accepted, with the reasons |
| `a.on(home)` returned a writable `a` | [D2](#d2-read-access-arrayondevice): always read-only |

## Considered and not taken

- **CUDA managed memory, HIP's `hipMallocManaged`.** The driver would page
  instead of Tack, but faults cost per access and are hard to predict, support
  varies (Windows WDDM, AMD's XNACK, Level Zero's shared memory), and it would
  change every allocation, the memory handed to other libraries included.
- **Dropping derived data instead of spilling it.** Recomputing is sometimes
  cheaper than a round trip, but spilling every array alike is simpler and
  predictable.
- **Pinned host memory for host copies.** Faster and asynchronous, but limited
  and costly to allocate. Ordinary memory first; pinned if spills dominate.
- **Writable copies** (several current copies, written anywhere, reconciled).
  Viskores does this, and it is what makes its `ArrayHandle` hard to reason
  about. Read-only copies cover #451 and spilling.

## Open questions

- **The name** of `on` (D2) and `run_on` (D3).
- **Host memory under pressure.** Copies and spills use host memory without a
  limit. A host budget can come later if it matters.
- **Copies across GPUs.** The model allows a CUDA copy of a HIP array, but the
  path goes through the host. Peer copies are not planned.
- **A copy outliving its use.** Copies stay until the array dies, a write makes
  them stale and spilling drops them, or `release_memory` is called. Whether
  stale copies should be freed eagerly is a measurement question.

## Steps

1. **Accounting, public** (D9). `tack.memory_info`, `reset_peak_memory`,
   `memory_peak`; `cached` from each backend's cache; the driver's free and
   total; integrated-device detection. Docs and tests.
2. **Copies and `on`** (D1, D2, D4's Metal alias). The copy table on root
   buffers, stamps, refresh; `on`; `to_device` from a current copy;
   `Array.touch()`. Tests on every backend: a write makes copies stale, `on`
   snapshots, Metal's alias waits for launches.
3. **`run_on`** (D3). Copies bound in dispatch and in template expansion; the
   read-only error with its remedy; the fast path's cost measured (D9). Then
   #451's CPU tail on it, measured against `data.to_device("cpu")` (0.27 s of
   copies and over 1 GB on AhmedML today).
4. **Residency** (D5, D6). Views' pointers through their roots; the backend lock
   and pin counts in every pointer reader; debug checks (D10).
5. **Spilling on a failed allocation** (D7) on CUDA, HIP and Level Zero; off on
   integrated devices and Metal.
6. **The budget** (D8), with `budget` and `over_budget` in `memory_info`.
7. **Validation on the GPUs.** AhmedML's sweep under a budget well below its
   peak (for example 8 GB on the RTX 6000 Ada): every step completes, the outputs
   match those without a budget, and the cost is measured. The M6 dataset on a
   16 GB GPU. HIP and Level Zero through their machines' tickets. An integrated
   device (GB10 or MI300A) with spilling off.

Steps 1 and 2 are independent. Step 3 needs 2. Step 5 needs 2 and 4.

## Progress

- **Steps 1-3** merged in #611 (2026-12-14): `tack.memory_info`,
  `memory_peak`, `reset_peak_memory`, `Array.on`, `tack.run_on`, and #451's CPU
  tail on Metal.
- **Steps 4-6** (2026-12-15, #387): `runtime/residency.py`. CUDA's, HIP's and
  Level Zero's buffers are `Resident` subclasses of their storage classes
  (`CUDABuffer(Resident, _CUDAStorage)`), which supply `_new_memory` and
  `_free_memory`; `_device_ptr` is a property that restores a spilled root, and
  a view's is its root's pointer plus its offset (D5). Each backend has one
  reentrant residency lock (Level Zero's `_launch_lock`), held by
  `GPUBackend.execute` from before the pointers are read until the launch is
  queued (`residency.Launching`), by device reductions and texture uploads
  (`holding`), and by every host access only long enough to pin (D6).
  `lang.array._allocate` makes room through `residency.allocate`: the budget
  first, then on failure the old collection and retry, then spilling (D7, D8).
  `memory_info` gained `spilled`, `spills`, `restores`, `budget` and
  `over_budget` (D9). Differences from the decisions above:
  - **CUDA and HIP launch under the residency lock alone** (D6 had them
    gain it beside the variant's `dispatch_lock`): two locks, an object per
    launch for the guard and two chained pointer properties cost 4.5 µs a
    warm CUDA launch on mustafar (37 to 42 µs). With the residency lock as
    the launch guard, the guard inline in `GPUBackend.execute` and a
    resident root's pointer one attribute read, warm launches measured as
    main's (37-38 µs with one array, 45-46 with six), and Tack's own
    dispatch, the driver call stubbed, 0.4-0.8 µs over main's 19-26 µs.
    Launches of different variants from different threads now wait for
    each other's binding and queueing.
  - **Copies are spilled, not dropped** (D7's first class): they go first, and
    being read-only, their host copy stays current, so after the first spill
    they cost no copy again.
  - **A launch's stores are counted before it restores its arguments**, so a
    root restored for an argument the launch may store to gets no current host
    copy (`holding`'s `written`); otherwise spilling it again kept the values
    from before the launch.
  - **No debug check (D10)**: a pointer is read through `_device_ptr` at each
    use and never kept, so a launch cannot bind a spilled one.
  - **CUDA's `release_memory` trims the pool** (`cuMemPoolTrimTo`), which the
    retry after spilling needs, since the pool keeps what is freed.
  - Tests: `test_spilling.py`, on a stand-in device (a CPU backend whose
    "device memory" is NumPy arrays under a capacity, so running out is tested
    anywhere) and on each CUDA, HIP and Level Zero device present, which the
    budget makes spill.
- **Step 7** (2026-12-15):
  - **AhmedML's sweep on CUDA** (`benchmarks/vtk_compare/ahmed_sweep.py
    --budget`, the RTX 4060 Ti's 16 GB, mustafar). Without a budget every
    step completes, Tack's arrays peaking at the whole GPU (14.9 GiB; 142
    spills, 61 restores, tetrahedralize's 140M tetrahedra among them). Under
    a 6 GiB budget the outputs of every step equal those without, the peak is
    8.0 GiB (963 spills, 781 restores; 33 allocations past the budget, where
    one operation's arrays needed more).
  - **AhmedML's sweep on HIP and Level Zero** (illyad's MI210, headroom's GPU
    Max 1100, both 64 GB). Without a budget Tack's arrays peak at 26.3 GiB and
    nothing spills; under 6 GB (5.6 GiB) every step's output equals the
    unbudgeted run's, the peak is 8.0 GiB, with 705 spills and 576 restores
    on HIP and 714 and 576 on Level Zero (24 allocations past the budget
    each), and the host holds the spilled arrays (27 GB peak, from 6).
  - **The ONERA M6** (DLR's, 15.5M points and 46.9M cells, as one VTU) on
    mustafar's 16 GB GPU through 17 steps (conversion, gradients, slice,
    contour, clip, threshold, edges, tetrahedralize, locator, probe, 200
    streamlines). Without a budget every step completes, peaking at 14.8 GiB
    (4 spills); under a 6 GB budget every output is the same, peaking at 6.6
    GiB (92 spills, 37 restores). On main, extract edges runs out of memory
    (1.4 GB asked for with 4.4 GiB live and 9.4 GB kept in CUDA's pool, which
    main's retry does not trim); the other steps agree.
  - **A real out-of-memory on CUDA**, no budget: eleven 2 GiB arrays (22 GiB)
    on the 16 GB GPU, made in 4.7 s with 8 GiB spilled, then each doubled by a
    launch (15 spills, 11 restores, 25.9 s); every value right.
  - **The quick tier with each GPU as the default device**: CUDA (mustafar),
    HIP (illyad's MI210) and Level Zero (headroom's GPU Max 1100) fail only
    tests that fail on main in the same environment (581, 583 and 586, which
    the machines' venvs and GPU defaults cause).
  - **A deadlock on main** turned up on HIP: a garbage collection inside the
    buffer cache's lock collected an array whose buffer went back to the
    cache on the same thread (`BufferCache`, now deferring such a buffer).
  - **Metal, the integrated case** (yavin's M1 Max, 64 GB shared): reported
    `integrated`, nothing spilled, and under an 8 MiB budget every allocation
    made and three counted past it; Metal's and the touched modules' tests
    (275) pass.
  - **jura's RTX 6000 Ada (47.5 GiB)**:
    - AhmedML under an 8 GB budget: every output unchanged; device peak 26.3 to 8.0 GiB, 604 spills and 464 restores, host RSS 6.2 to 24.4 GB.
    - The M6: equal with and without a budget and on main (16.4 GiB without; 7.5 GiB and 75 spills under it).
    - No budget: 62 GiB of arrays on the card, all right.
    - Warm launches equal main's; Tack's dispatch 0.25-0.45 µs above it.
    - The quick tier fails only main's tests.
    - A restore of 2 GiB took about 2.4 s, against about 1 s that the measured copy speeds (H2D 4.6-5.9 GiB/s, D2H 3.0-4.6) would give. Half the time goes elsewhere, not traced; a fresh host buffer per spill is one suspect.
  - Not yet: an integrated CUDA GPU, the DGX Spark's GB10
    ([#671](https://github.com/Kitware/tack/issues/671)), and the H100 on illyad,
    which needs a reset (MIG mode "GPU requires reset").

## Related

- [#386](https://github.com/Kitware/tack/issues/386): the GPU backends clear
  every new buffer. Independent, but it touches the same allocation code.
- [#462](https://github.com/Kitware/tack/pull/462): the allocation count this
  plan makes public.
- [#393](https://github.com/Kitware/tack/pull/393): array views, whose pointers
  D5 changes.
