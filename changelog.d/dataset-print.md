### Added

- `print` of a `tack.dataset` `DataSet`, `PartitionedDataSet` or topology
  describes it in VTK's `PrintSelf` style: cells and points, cell types,
  device, the geometry's and each field's space, values and storage, origin,
  time, sets, ghost marks and global ids, pieces one by one (the first eight).
  `repr` is one line (`DataSet(27 cells, 64 points, fields: u, v)`). A
  `vtkTackMeshData` prints its dataset under VTK's own lines, where VTK's
  `vtkPythonDataObject` has `OnPrintSelf`.
