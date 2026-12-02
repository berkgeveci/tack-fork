### Added

- A periodic box may leave axes open: `None` for a side, or for both of an axis's
  corners (`periodic=(None, None, span)` wraps z alone), in `PointLocator`,
  `connected_components`, `ghost_points`, `halo_catalog`, `outliers`,
  `point_normals` and the SPH algorithms. Along an open axis the bins cover the
  points, as without a box.

### Changed

- `PointLocator` (and every algorithm taking `periodic`) refuses a periodic box
  more than eight times the points' extent along an axis, naming the axis to
  leave open. Its bins tile the box, so a box of +-1e4 about data 20 across put
  200k points in a handful of bins: `connected_components` with a radius took
  4.7 s where a box the data's size took 0.03 s.
