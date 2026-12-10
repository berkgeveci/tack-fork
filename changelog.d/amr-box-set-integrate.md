### Added

- `integrate` takes an AMR hierarchy, over its box set: each region counted once,
  at its finest level, the ranks' sums added over MPI (AMR-Wind: 0.18 s against
  3.2 s for its boxes as pieces). `extract_cells` (by the box set's cell ids),
  `extract_points` and `extract_geometry` take one too.
