### Changed

- `cell_geometry` and `cell_quality` measure a hexahedron that is a box along the
  axes as a box, wherever it is held (an image, a rectilinear grid, an AMR box set
  or unstructured hexahedra): the volume its edges' product and the centroid its
  middle, the scaled Jacobian and Jacobian ratio exactly 1, the condition number
  from its edges. The results differ from before by rounding alone; on AMR-Wind's
  183M cells, 3.0 s to 0.14 s and 2.6 s to 0.12 s.
- `gradients` at the cells of a 3-vector field computes its three components in
  one pass (the same values, half the time).
- An AMR hierarchy keeps its box set's joined fields and marks, so a filter of the
  hierarchy no longer joins them again (0.2 s a call on AMR-Wind) while its boxes
  hold the same fields.
