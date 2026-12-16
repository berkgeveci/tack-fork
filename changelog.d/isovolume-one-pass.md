### Changed

- `isovolume` of structured grids of hexahedra or quads and of AMR box sets clips
  in one pass rather than twice. Each cell is clipped at the end of the range its
  corners call for, through both ends' tables, and only the cells that cross the
  whole range are clipped again, at the upper end. Grids with duplicate ghost
  points or cells use the two clips to preserve ownership. The output is the two clips'
  cell for cell and bit for bit, in another order, carried once. On AMR-Wind's
  box set (183M cells) it took 3.7 s and 8.7 GB against the two clips' 9.2 s and
  13.2 GB, less than one clip (4.6 s); on a 384³ image 0.83 s against 3.1 s on the
  CPU and 82 ms against 265 ms on an RTX 4060 Ti (#573).
