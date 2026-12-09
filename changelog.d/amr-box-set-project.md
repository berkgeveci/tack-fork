### Added

- `project` takes an AMR hierarchy: over its box set, cell values go to points by
  index (each point the mean of its box's cells around it, with no point links)
  and point values to cells by their corners' mean, each box's own, bit for bit;
  the target space is a space's class (`td.H1`) or a space of the box set. With
  `with_field` and `contour`, a hierarchy's cell field contours in three calls.
