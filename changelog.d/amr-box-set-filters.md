### Added

- More filters take an AMR hierarchy, over its box set, each checked to give
  what it gives box by box: `dot`, `cross`, `log_values`, `implicit_values`,
  `point_elevation`, `values_at_centers`, `cell_geometry` and `cell_quality` (a
  field an entity, bit for bit, `level=` for one level), and `clip`, `isovolume`
  and `extract_surface` (one dataset of the boxes' cells, `level_field=True` for
  each cell's level). A box set's surface is found by index, a group of
  same-shaped boxes at a time.
