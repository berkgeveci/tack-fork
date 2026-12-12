### Added

- `tetrahedralize`, `subdivide`, `mask` and `mask_points` take an AMR hierarchy:
  `tetrahedralize` over its box set, each box's hexahedra in 5 by their parity in
  the box's level as the box alone splits them; `subdivide` box by box, joined;
  `mask` and `mask_points` every n-th cell or point of the box set (of each rank's,
  over MPI), not of each box.
- `gradients` at the points of a 2D hierarchy's point data, across box faces, as
  in 3D.

### Changed

- `extract_surface` of a structured grid with hidden or refined cells (an AMR
  box set's groups) counts and writes its faces a batch of cells at a time on the
  CPU, not a cell at a time: the same faces, on AMR-Wind's box set 1.56 s to
  1.22 s.
- `AMRDataSet.with_field` no longer waits for the device's queued work.

### Fixed

- `gradients` at points and `project` to points of an AMR hierarchy with ghost
  layers (`ghost_cells`) read each box's stored values from its own corner, not
  its grown one, so values across box faces were other points' (in 3D every
  point's gradient was wrong): they are now the one grid's.
- `box_set(level_field=True)` of boxes that have a field `level` refuses it,
  naming the clash, where it replaced theirs. A filter of a hierarchy over MPI
  ranks finds the clash, and the fields a rank without boxes makes, from what the
  boxes have when it runs, not when their box set was first made.
- A hierarchy whose boxes have a point field and a cell field of one name runs
  over MPI ranks: what a box set tells other ranks of its fields could not be sent.
- A hierarchy's box set places a box with an origin of its own where it is, in
  the set's frame: filters over it (`mask`, `tetrahedralize`, the cuts) put such a
  box over the first's.
- Gradients at points and projections of a hierarchy with ghost layers over MPI
  ranks read around each box's grown extent from its neighbours on other ranks,
  where they read around its own and missed values at the grown faces.
