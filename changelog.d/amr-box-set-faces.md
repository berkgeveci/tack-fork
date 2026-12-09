### Changed

- `project` of an AMR hierarchy's cell values to points reads across box faces
  within each level: a point's cells outside its own box are read in the sibling
  box of the same level holding them (over MPI ranks, through a halo one cell
  deep), so boxes that share a point give it one value and a contour of the
  projected field has no seams along box faces. Where every cell around a point is
  in its level, the value is a ghost layer's projection's, bit for bit, without
  copying the siblings' cells; at a coarse-fine face, the mean of the level's own.
