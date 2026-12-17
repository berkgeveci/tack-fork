# AMR filters' memory audit (2026-12-17)

Every filter that takes an `AMRDataSet` (`tack.dataset.box_set.FILTERS`), run on AMR-Wind
(`plt255900`: velocity, temperature, q_criterion as f32; 4 ranks by space on one M1 Max,
CPU, 2 threads a rank), each in a 4-rank process of its own.

- `audit.py FILTER`: per rank, the peak the call allocates (Tack's count,
  `tack.memory_info`), what it leaves allocated, what it leaves cached on the hierarchy
  (`held.py`: every NumPy and Tack array reached from it, each address range once, by
  attribute), the output's own memory (what input and output hold together less the
  input's), and its time. `TRACE=1` adds what makes up the peak (`trace.py`: every
  allocation's first frame in `tack.dataset`, live at the peak, by site).
- `run.sh FILTER...`: each filter in its own process, into `results.jsonl`.
- `results.jsonl`: every filter; `traced.jsonl`: the largest, traced.

The data is 1,017 MB a rank (the fields and the ghost marks). Plan:
`docs/design/plans/amr-filters-memory.md`.
