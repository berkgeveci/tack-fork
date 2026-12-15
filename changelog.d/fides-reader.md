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
