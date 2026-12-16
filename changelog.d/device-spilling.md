### Added

- Spilling to host memory on CUDA, HIP and Level Zero (#387, the device-memory
  plan's steps 4-6): when an allocation fails, Tack frees the device memory of
  the arrays it used least recently, keeping their values in host memory, and
  tries again; a launch that uses one restores it. Host reads and writes of a
  spilled array use its host memory. Not on integrated GPUs; `TACK_SPILL=0`
  turns it off.
- `tack.set_memory_budget(limit, device)`: spill before Tack's arrays pass a
  budget, in bytes or as a fraction of the device's free memory. Past it, where
  nothing more can be spilled (and on devices that do not spill), the
  allocation is made and counted.
- `tack.memory_info` reports `spilled`, `spills`, `restores`, `budget` and
  `over_budget`; `reset_peak_memory` zeroes the counts.

### Changed

- On CUDA, `release_memory` (which a failed allocation calls before trying
  again) trims the device's memory pool, so a large allocation can use what
  the pool kept in smaller pieces.

### Fixed

- HIP could deadlock when a garbage collection ran inside its buffer cache
  (`BufferCache.take`, `give` or `clear`) and collected an array, whose buffer
  went back to the cache on the same thread while it held its lock; such a
  buffer is now kept once the lock is released (seen in illyad's HIP quick
  tier).
