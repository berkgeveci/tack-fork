### Added

- What filters of an AMR hierarchy give back: `AMRDataSet.with_field(name, field)`
  puts a field of the hierarchy's box set (as `magnitude` or `cell_centers` of the
  hierarchy give it) on every box, each box's share a view of the field's array, in
  148 ms over AMR-Wind's 15,598 boxes; `level_field=True` gives each cell `threshold`
  makes its level, as a cell field `level`; `level=k` takes one level's boxes. Also
  on `amr.box_set(level=, level_field=)`.
  `amr.box_set(level=k, refined=True)` takes a level with the cells a finer level
  covers unmasked, to compare it with the finer data.
