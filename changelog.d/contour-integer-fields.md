### Changed

- `contour` takes an integer field (a mask, labels), contoured as values of the
  geometry's floating type, as VTK's contour filters take one: a mask of zeros
  and ones at 0.5 is the surface between them. It raised `TypeError`.
