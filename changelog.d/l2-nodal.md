### Added

- `tack.dataset.from_nodal` reads an `L2` field from values at a producer's own
  nodes (a DG solver's solution points), given per shape and order as
  parametric coordinates, into Tack's `L2` space of the same polynomials:
  exact, on hexahedra, tetrahedra, wedges and pyramids (Bergot's space, in the
  18-node space at order 2), as well as segments, triangles and quads, with an
  order per cell. `to_nodal` gives a field's values back at those nodes, and
  `tack.dataset.nodal.nodal_modes` the orthogonal modes the matrices are built
  from. Hexahedra already at Gauss-Legendre points keep the producer's array.
- `tack.dataset.bases.l2_nodes`: where an `L2` space holds a cell's values, per
  shape, order and family.
- `L2` with an order per cell takes pyramids of order 2 and up.
