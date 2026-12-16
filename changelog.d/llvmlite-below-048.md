### Fixed

- `tack-core[cpu]` requires `llvmlite<0.48`, the last built on LLVM 20.
  llvmlite 0.48 to 0.50 (LLVM 22.1; 0.50 is the newest on PyPI and what PyMFEM's
  numba 0.68 brings in) aborted the process while compiling contour kernels on
  recent x86 CPUs and computed `cell_quality` wrongly where it vectorized with
  gathers.
  A numba release that needs llvmlite 0.48 or later can't be installed beside it
  (with PyMFEM, numba resolves to 0.65.1). The cap goes once a llvmlite built on
  LLVM 23, which fixes both, is out.
