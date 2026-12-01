### Added

- `TackOctreeLazyReader` (`tack.interop.vtk.octree_data`) reads an octree file's
  per-piece meta-data when opened and only the fields its consumers request through
  the pipeline. The meta-data are VTK meta-data keys, copied downstream: `FIELDS`
  and `FIELD_ASSOCIATIONS` (where each field will be in an output: the contour
  rewrites them to points), and per piece of every step `STEP_PIECES`,
  `PIECE_NODES`, `PIECE_BOUNDS` and `PIECE_RANGES`. The request is `FIELDS_REQUEST`,
  a string vector request key VTK carries upstream; the octree filters that compute
  with a field add it, and the algorithms that take part say so
  (`takes_field_requests`). Without a request the reader gives the octree's
  structure alone; names the file does not have are ignored. It keeps what it read,
  up to `cache_bytes` (4 GiB by default): each step's structure and fields as host
  arrays, so another field reads that field alone and a step read before is not
  read again; and the step's octree on the device, each output a view of it (the
  same view for the same fields), so branches asking for different fields each get
  theirs, and a filter runs again only when its own request changes. Needs VTK's
  vector request and meta-data key types.
- `octree_io.read_metadata`, `read_host`, `build_octree` and `add_fields`: a step's
  block meta-data without its nodes, its structure and fields read separately, and
  fields added to a built octree.
- `OctreeDataSet.with_fields(names)`: the octree with those fields alone, a view
  sharing its structure and everything derived from it (geometry, children,
  neighbours: made once for the octree and all its views); a copy of a view is a
  plain octree.
- `OctreeDataSet.geometry_dtype`: the type an octree's geometry is made in (None:
  f64 where the device has it, as before); the lazy reader's octrees make it in f32,
  half f64's memory.
- `step_index(times, time)`: the step a time shows (the last at or before it), one
  lookup for a read, its ranges and its bounds.
- `tack.interop.paraview.describe` reads what a wrapper without a panel says of its
  parameters: `OPTIONAL_FIELDS` and `FIELD_ATTRIBUTES` for its fields, and
  `PARAMETER_RANGES` (`("field", parameter)`) for a number's useful values. The
  octree threshold, clumps and contour declare their `field` an optional cell field
  and their limits and value its range.

### Changed

- The 3D octree contour (`octree_contour.contour`) carries the octree's other scalar
  fields to its points, interpolated along each point's dual edge with the
  contoured field's weight, as the dual grid's contour carries its point fields.
- On a reader that reads on request, the octree threshold, clumps and contour with
  no `field` ask for none and compute nothing, rather than taking the first field.
- `octree_io.write_octree` stores each block's box in world coordinates and each
  field's range over the block (`block_ranges`, NaNs skipped).

### Fixed

- The octree plane cut no longer warns "overflow encountered in cast" on a device
  without f64 (Metal): its running extrema start at infinity, not at f64's maximum.
