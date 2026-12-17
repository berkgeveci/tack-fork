### Added

- `tack.interop.fides`: Fides data (ADIOS2 files and streams, in-memory Conduit
  nodes, read through a Fides data model) as Tack datasets, through Fides'
  Python bindings and without VTK. `Reader` reads a data model step by step
  (times, field and block selection, streams, a `world` whose ranks share the
  blocks), `read` reads one step, and `to_dataset` converts an IR read
  otherwise. Every regular kind of Fides data is read: uniform, rectilinear,
  explicit and component points; structured, single-type, explicit and polydata
  cells; point and cell fields, `vtkGhostType` as ghost marks, several named
  datasets as a `dict`. The IR's arrays are shared, not copied, and its implicit
  forms stay implicit. Whole-dataset fields (VTK's field data) are left out with a
  warning until #677. Plan: `docs/design/plans/fides-reader.md`.
- `tack.interop.fides` reads Fides' finite-element data model: cells in blocks
  of one shape, held as they are (`UnstructuredTopology.from_cell_blocks`, each
  block a shape group over its own rows); fields in `H1` (with dof tables),
  `L2` (one order or an order per cell), `Constant` and point or cell values,
  with units; a curved geometry; ghost marks, global ids and point, cell and
  face sets. Fides' array descriptors become Tack's implicit arrays.
- `tack.interop.fides` reads Fides' tack layout, a schema body with `geometry`,
  `cells` and `fields` (Fides' `docs/dev/tack-layout.md`): a structured grid
  with implicit points, VTK's mixed cells, or blocks of one shape each; a
  geometry of any order (its first values the points, a dof table per block);
  fields in `H1`, `L2` (one order or an order per cell; cell data as
  `Constant`), `points` and `cells`, with units; and `L2` fields at the
  producer's own nodes (`basis: "nodal"`), read through `from_nodal`; ghost
  marks and global ids of cells (a cell entry's) and of points (the geometry's).
  An item with a block-structured AMR `hierarchy` is an `AMRDataSet`: a box an
  image at its level's spacing, its fields views of its block's arrays (the
  interior copied where boxes have ghost layers, AMReX's blocked components
  joined into tuples).
  An item of octree forests (a structured grid of roots `refined` into octrees)
  is an `OctreeDataSet`, every partition's whole trees joined.
- Fides now gives every data set in the tack layout's IR, the regular data model's
  too: `tack.interop.fides` reads polydata as entries of cells of any size
  (`poly_vertex`, `polyline`, `polygon`, `triangle_strip`) and leaves
  whole-dataset fields out with a warning, as for the regular IR.
- `tack.interop.catalyst.FidesChannelReader`: the reader ParaView's Catalyst
  uses for a `fides_conduit` channel of the tack layout (or the
  `finite_element` prototype), found through the entry points
  `paraview.catalyst.fides_readers` that `tack-dataset` declares; its output is
  a `vtkTackMeshData`.
- `tack.interop.vtk.fides_reader.TackFidesReader`: Fides data in a VTK pipeline,
  read through `tack.interop.fides`. A regular data model gives VTK's data (a
  `vtkPartitionedDataSet`, or a named `vtkPartitionedDataSetCollection`), sharing
  Fides' arrays; a finite-element one gives a `vtkTackMeshData`; one of several
  datasets a named collection, each of its own kind. Time steps, pieces and an
  array selection, as VTK's readers have them, and streams a step at a time
  (`StreamSteps`, `PrepareNextStep`, `GetNextStepStatus`), as
  `vtkFidesReader`'s. `tack.interop.fides.Reader.advance(wait=False)` and `time`
  serve streams without waiting.
- Tack's VTK algorithms run on a collection whose partitioned datasets hold
  `vtkTackMeshData`, each result Tack's too; such a partitioned dataset was
  taken for an empty one, and its result left out.

### Fixed

- `dataset_to_vtk(copy=False)` shares the connectivity of cells of one size
  (implicit offsets beside an int64 connectivity) rather than copying it.
