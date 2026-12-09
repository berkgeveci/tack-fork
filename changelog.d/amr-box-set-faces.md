### Added

- `gradients` (at the cells) and `flow_quantities` take an AMR hierarchy, over its
  box set: each box's own, bit for bit. With `project` across box faces, an AMR
  code's velocity on the cells gives its vorticity in three calls, with no seams
  between sibling boxes. A cell field itself, and gradients at the points, are
  refused, naming the remedy.

### Changed

- `project` of an AMR hierarchy's cell values to points reads across box faces
  within each level: a point's cells outside its own box are read in the sibling
  box of the same level holding them (over MPI ranks, through a halo one cell
  deep), so boxes that share a point give it one value and a contour of the
  projected field has no seams along box faces. Where every cell around a point is
  in its level, the value is a ghost layer's projection's, bit for bit, without
  copying the siblings' cells; at a coarse-fine face, the mean of the level's own.
