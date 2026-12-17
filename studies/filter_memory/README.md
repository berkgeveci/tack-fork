# Filters' memory audit: images, curvilinear grids, meshes (2026-12-17)

Every filter of `tack.dataset` that applies to a volume dataset, on three kinds, each
filter in a process of its own (one M1 Max, the CPU, `main` 04d9f425), measured as
`studies/amr_memory` measures:

- `uniform`: a generated 320³ image (32.8M points): a scalar, a vector and a scalar
  on the points, 655 MB.
- `curvilinear`: LANL's fire `comp.out.25500_part.vts`, 450×450×76 (15.4M points),
  ten point fields and velocity as a vector, 985 MB.
- `unstructured`: DLR's M6 wing `m6.vtu`, 46.9M mixed cells, 15.5M points, eight
  point fields and velocity as a vector, 2,032 MB.

`python audit.py KIND FILTER` prints one JSON line (`TRACE=1`: the peak by
allocation site); `run.sh KIND` runs every filter. VTK reads the files: the
`tack-dev` build (`PYTHONPATH`, see `run.sh`). `results.jsonl` holds every run,
`traced.jsonl` the largest, traced. Plan: `docs/design/plans/filters-memory.md`.
