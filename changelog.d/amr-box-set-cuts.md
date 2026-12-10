### Added

- `contour`, `slice` and `slice_plane` take an AMR hierarchy: each group of
  same-shaped boxes of its box set is stacked into one structured grid, the layers
  between boxes hidden, so flying edges runs on it; a slice leaves out the boxes its
  plane cannot cut. Each box's surface is what box by box gives. On AMR-Wind, a
  contour of the projected vorticity takes 1.0 s against 21 s box by box (the same
  21.8M triangles), a slice through the middle 0.14 s against 15.5 s. `level=` and
  `level_field=` as for `threshold`; over MPI ranks, one dataset a rank.
  The fields carried are read where they are, not copied (with six point fields on
  AMR-Wind, a peak of 1.3 GB above the input instead of 5.9).
