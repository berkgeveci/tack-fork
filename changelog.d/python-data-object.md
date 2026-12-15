### Added

- `tack.interop.vtk.mesh_data.vtkTackMeshData`: a Tack dataset (one dataset or
  pieces) as a data object of its own in a VTK pipeline, so higher-order data
  goes between Tack's VTK algorithms whole: spaces of any order and basis,
  `L2` fields, fields on faces and edges. Where VTK has
  `vtkPythonDataObject` (newer than VTK 9.7.1), every Tack algorithm takes
  one and gives one (the reductions give their tables): Tack's data stay
  Tack's, whatever their orders, and VTK datasets stay VTK datasets.
  `ToMeshData` makes one from a VTK dataset or a cell grid, and `FromMeshData`
  gives VTK cells back, as one `vtkUnstructuredGrid`, warning about the
  fields VTK has no place for and refusing higher-order cells it cannot
  write as VTK's. `Project`'s `to` takes `"H1:<order>"` and
  `"L2:<order>"`.

### Fixed

- `Clip` and `Threshold` (`tack.interop.vtk.algorithms`) of a higher-order
  field on VTK's higher-order cells failed with "made a
  vtkPartitionedDataSet, where its output is a vtkUnstructuredGrid": they now
  give one grid of the cells kept whole, still VTK's higher-order cells, and
  the cut ones.
- `dataset_to_vtk(data, higher_order=...)` of a dataset on a device other
  than the default one made its arrays on the default device and failed.
