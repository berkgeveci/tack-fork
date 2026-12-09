### Added

- `gradients` at the points of a 3D AMR hierarchy's point data, across box faces
  within each level: a point's cells are found in its level, a sibling's cell (on
  another MPI rank through a halo of its points) giving its gradient at the point
  as the sibling computes it, so boxes sharing a point give it one gradient. Inside
  a box, each box's own, bit for bit; scalar and vector fields.
