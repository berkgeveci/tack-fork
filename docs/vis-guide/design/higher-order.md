# Higher order: bases, spaces and the cuts of curved data

A field above order 1 is a polynomial inside each cell, and a curved cell is
one whose geometry is such a field. Tack holds both at any order, on every
shape with a reference element, and its algorithms see the polynomial, not
only the values at the corners. This record describes how: the bases and how
values are numbered, the views kernels read them through, and how the filters
that cut (`contour`, `slice`, `clip`, `threshold`, `isovolume`) handle data
whose cuts bend inside cells. It gives the decisions, the measurements behind
them, and what was considered and not done.

The user's view of the same subject is
[Higher-order and finite-element data](../../data/higher-order.md) and
[Cell types and bases](../16-cells-and-bases.md). Where an `L2` field's values
sit in memory has its own record,
[The coefficient layout of L2 fields](coefficient-layout.md).

## The parts

- **Bases** (`tack.dataset.bases`). On the host, in f64: the 1D node families,
  their barycentric weights, the matrix from values to Bernstein
  coefficients, the lattices of simplices, wedges and pyramids, and for each
  shape and order where each node's value lives (`dof_tables`).
- **Spaces** (`spaces.H1`, `spaces.L2`). A space is a family, an order and a
  basis: `H1(data, order=p, basis=...)`, `L2(data, order=p, basis=...)`.
  `basis` is one of `"gauss_lobatto"`, `"equispaced"`, `"gauss_legendre"`
  (`L2` only), `"bernstein"` and `"serendipity"` (`H1` of order 2 only).
  `H1` may also take an element-to-DOF table (`dofs=`).
- **Views** (`views.py`). The device classes kernels read a field through:
  `_TensorBasis` and its `_H1TensorField`, `_L2TensorField` and
  `_H1TensorGeometry` on segments, quads, pixels, hexahedra and voxels;
  `_SimplexPolynomials` on triangles and tetrahedra; `_WedgePolynomials` on
  wedges; `_L2PyramidOrderField` on pyramids above order 2. Each field view
  also bounds the field over a cell (`value_range`, `flatness`), and each
  cell view bounds a curved cell (`control_box`) and inverts its map
  (`curved_to_parametric`).
- **Subdivision** (`algorithms/subdivide.py`). `subdivide(data, level)`, and
  the refined dataset the cutting filters run their linear algorithm on
  (`_refined`, `subdivided_contour`, `split_by_range`).
- **Exact crossings** (`algorithms/_crossings.py`). Each crossing of a
  sub-cell's edge moved to the field's own root along it.
- **Bernstein conversion** (`_bernstein.py`). Fills a Bernstein space from
  values at nodes, and back.

A cut of high-order data goes through these steps:

```mermaid
flowchart LR
    A["flag cells whose<br/>Bernstein bound<br/>holds the value"] --> B["choose the level:<br/>subdivision= or<br/>tolerance="]
    B --> C["refine the flagged cells:<br/>lattice points numbered,<br/>each evaluated once"]
    C --> D["the linear filter<br/>on the sub-cells"]
    D --> E["carry: crossings<br/>at the field's roots"]
```

## Bases

A basis is a shape, an order and a family. On the tensor shapes a family is
fixed by its 1D nodes on `[0, 1]`, so every tensor family is one
implementation with a table of nodes. A cell's nodes are the products of the
1D nodes, numbered lexicographically with the first axis fastest, and a node's
function is the product of 1D Lagrange polynomials in barycentric form.

**Three node families, and Bernstein.** `gauss_lobatto` (MFEM's default for
`H1`, Nek5000's, deal.II's) is better conditioned than equispaced nodes at high
order. `equispaced` is VTK's Lagrange cells', Exodus's and gmsh's.
`gauss_legendre` (MFEM's default for `L2`) has no node at the ends, so it serves
`L2` alone: shared values need nodes on the cell's boundary. `bernstein` holds
coefficients, not values at nodes; its "nodes" are its Greville points and its
"weights" the binomial coefficients, so it reads through the same tables. At
order 2 or less the closed families have the same nodes, and the space keeps
no basis there (`_basis_param`), so equal spaces are one object.

**Tables made once on the host, in f64.** `bases.nodes` finds Gauss-Lobatto and
Gauss-Legendre nodes by Newton's method on Legendre polynomials and mirrors the
upper half from the lower, so the nodes are symmetric about 0.5 to the last
bit. An edge read from either end then sees the same nodes.

**Tables reach kernels as small arrays, not constants.** The nodes, weights and
Bernstein matrix are device arrays in the field's own float type
(`Space.attributes(group, dtype)`, `spaces._basis_tables`). Typed constants
would be baked into the code like literals, but a device class cannot index a
table constant at a runtime index. Arrays in the field's type also keep an f32
field's tables in f32, as Metal, which has no f64, needs.

**The order is compiled in.** `views.of_order(mixin, order, bernstein)` makes
one class per mixin and order, with `ORDER` a class constant, so loops over a
cell's `(p + 1)^d` values have fixed trip counts and views of one order share
their compiled kernels. Lagrange families of one order differ only in their
tables, so they share code too. Bernstein puts `_BernsteinPolynomials` (or
`_SimplexBernstein`, `_WedgeBernstein`) in front of the Lagrange mixins.

**Simplices and wedges are equispaced.** A triangle's or tetrahedron's lattice
is `(i, j, k) / p` with `i + j + k <= p` (`bases.simplex_lattice`), its basis
Silvester's product of per-corner factors (`simplex_basis` on the host,
`_SimplexPolynomials` on the device). A wedge's is the triangle's lattice in
`p + 1` layers (`wedge_lattice`), its basis Silvester's over the triangle's three
barycentric coordinates and the segment's two (`_WedgePolynomials`). Above
order 2 other families are refused there (`_refuse_simplex_nodes`), with the
remedy in the message. Equispaced is also what VTK and gmsh write, and a mesh
that mixes hexahedra and wedges then has one family whose quad faces match.
So the default `basis` is equispaced where the mesh has simplices, wedges or
pyramids above order 2, and Gauss-Lobatto elsewhere (`_default_basis`).

**Serendipity is read as the full order-2 space.** `H1(order=2,
basis="serendipity")` stores the points' values and one per edge, exactly the
first values of `H1(order=2)`. Its views read `_serendipity.full_values`: the
stored values followed by each quad face's centre and each cell's inside, which
the serendipity functions determine, summed smallest first (`_sorted_sum4`) so
every cell and piece writes the same bits. Kernels then see an ordinary order-2
field and compile nothing new. Computing the centres inside the views made
kernels compile 6 to 12 times slower.

## How values are numbered

**Tack's own numbering, by entity.** An `H1` space numbers its values by the
entity that holds them: the points first, by point id, then each edge's
interior values, then each face's, then each cell's. So a field of order 2 or
more begins with ordinary point data, and order 2 is the special case of the
rule. Each interop permutes into this numbering rather than Tack adopting one
format's. `L2` numbers each cell's values together, in node order.

**Shared values are oriented by the entity.** A cell reads an edge's values
from the edge's lower point id (`edge_sign`) and a quad face's in the frame of
the face's own row (`face_orientation`). A triangle face's values run from its
corner 0 toward 1 and 2, placed in the cell by `_SimplexFaces.simplex_face_dof`.
Cells turned any way therefore agree on a shared value: polynomials of degree
`p` are reproduced to 1e-14 on hexahedra turned through all 24 rotations.

**Ids within a dataset, positions across pieces.** Orientation by point id is
right inside one dataset. Pieces number their points independently, so
anything that must give the same bits on every piece (subdivision's lattice
points, Bernstein coefficients on edges and faces, exact crossings) orients an
entity by its corners' positions instead (`ghosts._before`,
`subdivide._edge_step`, `_face_steps`, `_triangle_order`).

**An element-to-DOF table as it comes.** `H1(..., dofs=table)` takes a row per
cell listing each node's value index, as MFEM and VTK's cell grids store
fields. The views put `_TableDofs` (a lookup in the table) in front of the
space's own, so imported data needs no renumbering. A row's corners must be the
cell's points (`spaces._checked_table`). A filter's output numbers its values
by entity again.

## Bounds and curved cells

**Every field view bounds the field over a cell.** A polynomial in Bernstein
form lies between its least and greatest coefficients. `value_range(c)` takes
the cell's values to Bernstein coefficients, one axis at a time by the 1D
matrix on tensor shapes (`_TensorRange`), and returns the extremes.
`flatness(c)` returns the largest distance of a coefficient from the corner
coefficients' multilinear interpolation, which bounds what linearizing the
cell at its corners loses. Both work in two local arrays of `(p + 1)^d`
values, 343 at order 6. At order 2 on hexahedra and quads the bound includes
the interior coefficient, without which it is not a bound.

**Curved cells are located as they are.** A cell view's `control_box(c)` is
the box of the geometry's Bernstein control points, which holds the curved
cell (`_CornerBox` for straight cells). `curved_to_parametric`
(`_CurvedNewton`, `_SimplexNewton`, `_WedgeNewton`) runs Newton's method on
the cell's own map from its parametric centre, then a few polishing steps.
The cell locator uses both, so `probe`, `advect` and anything else that finds
cells sees the curved cell. Bounding and inverting a cell by its corners missed
points where the cell bulges past them, off by 1.6 when probing a bent grid at
its nodes.

**A curved geometry is an `H1` field of any order.** On hexahedra and quads an
order-2 geometry reads as `_H1TensorGeometry` of order 2 (the same layout) for
its control points, while order-2 fields there keep `_H1Order2Field`.

## Subdivision for the cutting filters

The linear filters cut each cell along its edges. On high-order data they run
unchanged on a refined linear dataset made of only the cells the cut can
reach.

**Bound and cull first.** A cell whose `value_range` cannot hold any of the
values is dropped (`_straddling`). `slice` contours the function's values in
the geometry's space (`implicit_values`), bounded the same way. For `clip` and `threshold` a cell wholly on the kept side
is kept whole and stays curved and of its order; only cells the bound says may
be crossed are refined (`_by_range`).

**Refine uniformly at one level.** One scan compacts the flagged cells. Each
becomes `level^d` linear sub-cells, numbered by arithmetic from its slot, so
the sub-cells need no counts of their own. Tensor cells give
hexahedra, quads or lines. Simplices give Freudenthal's sub-simplices
(`bases.simplex_subdivision`), wedges Freudenthal's triangles in layers
(`wedge_subdivision`), pyramids layered pyramids and tetrahedra
(`pyramid_subdivision`). A mesh of several families is refined a family at a
time and the parts joined at their lattice points.

**Lattice points numbered as an `H1` space's nodes.** A cell's lattice points
at level `s` are exactly the nodes of the equispaced `H1` space of order `s`,
so each point takes that space's number by entity, and every cell holding it
names it alike. A stable sort of the ids gathers each point's entries, and each
point is evaluated once. A continuous field and the geometry therefore have one
value at a shared point, to the bit, and cuts through neighbouring cells meet
without cracks. There are no atomics, no deduplication by tolerance and no
merging after the fact.

**Each lattice point evaluated where every piece agrees.** A corner is the
stored corner value. A point on an edge or face is computed from that entity's
values alone, its trace, in a frame its corners' positions fix
(`_trace_values`, `_trace_straight`, `_trace_curved`, and the simplex
variants). Every piece holding any cell around it then computes the same bits.
An interior point, or any point of an `L2` field, is computed in the cell every
piece chooses alike: the lowest global id, else the first centroid by position
(`_evaluators`, `_cell_ranks`). An `L2` geometry shares nothing, since cells
that share points in the topology need not meet in space.

**Sub-cells carry like any filter's cells.** Each sub-cell's source is its
parent, so `carry`, cell fields and global ids work unchanged. With ghost marks,
each lattice point is marked as `carry` marks a point it makes
(`_lattice_marks`) and each sub-cell takes its parent's, so each piece's cut is
its share of the whole's.

**The default level is the largest order.** Without `subdivision=` or
`tolerance=` the level is the largest order of the field and the geometry
(`default_level`). Order-1 data is then unchanged, and an equispaced field's
lattice is its own nodes. `subdivision=1` with `exact=False` is the cut of the
cells linearized at their corners.

**A tolerance chooses one level for all cells.** `tolerance=`, in the field's
unit, takes the largest `flatness` `D` over the flagged cells. A lattice of `s`
steps divides that error by about `s^2`, exactly for a quadratic, so the level
is `ceil(sqrt(D / tolerance))`, at most `MAX_LEVEL` (32) (`level_for`). The
level is global because a level per cell would put different points on a face
two cells share, and the surface would crack.

## Exact crossings

On sub-cells a linear filter puts a crossing where the straight line between
two lattice values crosses the value. The field is still a polynomial along
the sub-edge, so that point is off the true surface by up to the
linearization's error. With `exact=True`, the default, each crossing moves to
the field's own root along its sub-edge.

**Placed through `carry`.** The refined dataset holds a `Crossings` object
(`refined._crossings`). When the linear filter carries its new points, `carry`
asks it to place them (`Crossings.located`), and every field and the geometry
are then evaluated at the roots instead of between the lattice values. The
linear filters need no change.

**Each root found where every piece agrees.** A crossing's holding cell is the
first by rank among the refined cells holding both its ends (`_holding`). Its
sub-edge lies on the smallest entity of that cell holding both ends, an edge, a
face or the inside (`_ends`), and is walked from the end first in that entity's
frame (`_oriented`). A root on an edge or face is then computed from that
entity's trace, as a lattice point is, and pieces agree to the bit.

**A fixed number of Illinois steps.** `_roots` runs at most `ROOT_STEPS` (32)
Illinois steps (regula falsi that halves a stale end) on the field less the
nearest value, bracketed by the lattice values the filter crossed between. It
stops early when a step makes no progress. The first step is the linear
crossing, so the root stays between the ends and the filter's cells stay
valid. The count is fixed so the bits are.

**Steps on an interpolant, not the field.** Along a sub-edge an `H1` or `L2`
field is a polynomial of known degree: `p` along a hexahedron's axis-parallel
sub-edge, more on a diagonal one (`_line_degree`). `_roots` samples it once at
the Chebyshev-Lobatto points of that degree and runs the steps on the
barycentric interpolant (`_interpolated`), the same polynomial, up to degree
`MAX_DEGREE` (8); higher degrees evaluate the field at each step. This is
generic over bases and shapes. An `L2` field's ends are also evaluated in the
holding cell, since a shared lattice point's value may be the neighbour's.

**Isovolume chains two clips.** `isovolume` is `clip` at `lower`, then `clip`
below `upper` of that output. Through subdivision the first clip's output
records its crossings (`Chained`). A second crossing whose ends lie on one
sub-edge (two lattice points, or a lattice point and a first crossing on a
sub-edge from it) is rooted between where its ends are along that sub-edge
(`_chained_ends`, `_bracketed_roots`). Edges to a hexahedron's clip centroid
stay straight, since two first crossings never bracket the second value.

## Clip and threshold keep what they need not cut

`clip`, `threshold` and `isovolume` of high-order data go through
`split_by_range`. Cells the bound places wholly inside the range are kept as
they are (`_keep_cells`), curved and of their order. Cells wholly outside are
dropped. The rest are refined and cut by the linear filter. The result is
`PartitionedDataSet([whole, part])`.

**The whole part owns the seam.** The kept cells' corners also appear in the
cut part. `_refined(..., elsewhere)` marks them with the point field `SEAM`,
carried through the cut as a field, and `_seam_marked` turns it into
`DUPLICATEPOINT` on the cut part. Reductions over both parts count each point
once. Marks are not used directly because `carry` drops marked points it cannot
place.

**Any `L2` field goes through subdivision.** `clip` reads an `L2` field cell by
cell, so even orders 0 and 1 go this way, since the linear clip needs one value
per point. An `L2` order per cell is cut at its highest order.

## Pyramids

**Order 2 is VTK's 18-node pyramid** (corners, edge middles, the base's centre,
the triangle faces' centroids). Its functions are polynomials in the collapsed
coordinates, stored as twelve times their tensor Bernstein coefficients
(`shapes._PYRAMID_QUADRATIC`), so values, bounds and control boxes come from
Bernstein sums (`_PyramidRange`, `_H1PyramidGeometry`). A table of monomial
coefficients lost precision in f32.

**A pyramid's face shared with a tetrahedron or a wedge.** Their order 2 has no
node at a triangle face's centre. `H1`'s layout keeps that value only where
every side of the face is a pyramid; elsewhere the pyramid reads the
quadratic's value there from the face's corners and edge middles
(`_PyramidCentres`), so its trace is the neighbour's. Storing an independent
value there made the field jump by 0.03 across the face for a cubic.

**From order 3, Bergot, Cohen and Duruflé's space**, the one VTK's modal `G`
pyramid has, which holds every polynomial of degree `p`. Its nodes are layered
(`bases.pyramid_nodes`: layer `k` at height `k/p`, a grid of `(p - k + 1)^2`
nodes). Each nodal function is converted on the host, exactly, through the
inverse Vandermonde of Legendre modes, into tensor Bernstein coefficients in the
collapsed coordinates (`pyramid_bernstein`). The view
(`_L2PyramidOrderField`, `of_pyramid_order`) then evaluates by Bernstein sums
and bounds by the coefficients, as other shapes do. `H1` uses the same space
with values shared by entity, placed as a wedge's. Only equispaced nodes exist,
and a curved pyramid above order 2 is refused.

**Subdivision cuts pyramids at any level**, layer by layer: upright pyramids on
each layer's squares, upside-down ones under the layer above, tetrahedra in the
gaps (`_pyramid_layers`; at level 2, 6 pyramids and 4 tetrahedra). The base's
squares and the triangle faces' triangles are the ones the neighbours'
sub-cells have. Pyramids have no trace kernels and no exact crossings: a shared
lattice point comes from the chosen cell, and crossings stay on the straight
line. A mesh mixing families has no exact crossings either, since `Crossings`
serves one family.

## Interop

**MFEM** permutes values of any order into Tack's numbering where MFEM's nodes
match Tack's, copies the coefficients of MFEM's positive bases into Bernstein
spaces, keeps MFEM's own numbering with `dofs="table"`, and evaluates any other
basis at Tack's nodes. `mfem_grid_function` goes back.

**VTK's Lagrange and Bezier cells** go both ways
(`dataset_to_vtk(..., higher_order=True)` or `"bezier"`). Reading matches each
VTK node to Tack's by its parametric coordinates (`interop/vtk/_lagrange.py`).
Bezier cells read into Bernstein spaces. VTK's quadratic cells map to
serendipity.

**VTK's cell grids** (`interop/vtk/_cellgrid.py`) copy order-1 attributes and
resample other bases through VTK's own evaluator at Tack's nodes.

**Values at a producer's own nodes** (`dataset/nodal.py`). A DG solver keeps each
cell's values at nodes of its choosing, such as Gauss points or a quadrature rule
on simplices. Those values form a nodal basis of a space Tack already has: `Q_p`
on tensor shapes, `P_p` on simplices, their product on wedges, Bergot's space on
pyramids. `from_nodal` therefore converts exactly, with one matrix per (shape,
order) mapping the producer's nodes to Tack's (`bases.l2_nodes`), and `to_nodal`
inverts it. The matrices come from orthogonal modes (`nodal_modes`: Legendre,
Dubiner, Bergot with its Jacobi weights), with the Vandermonde's columns scaled
before the solve. Monomials reached a condition number of 3e5 on an order-5
tetrahedron, against 113 for the worst mode set (equispaced hexahedra of order
5). Where the producer's nodes are Tack's in another order, the conversion is a
reordering. Gauss-Legendre hexahedra in Tack's order keep the producer's array.
An order-2 pyramid is the exception: the producer's space has 14 functions, and
Tack stores the field in VTK's 18-node space, which contains them. The
conversion runs on the host when the data is read, about 0.3 s for 17M values.

## Measurements

**Accuracy of the level.** A sphere's order-3 contour, with crossings on the
straight line, closes at every level, and its error falls about as `1/s^2`:

| level | 1 | 2 | 3 | 4 |
|---:|---:|---:|---:|---:|
| error | 4.0e-2 | 1.1e-2 | 5e-3 | 2.8e-3 |

Tolerances from 1e-1 to 1e-3 were met with a margin of 5 times or more, so the
`D / s^2` estimate is conservative.

**Bounds on a GPU.** The bound kernels keep two arrays of 343 values per thread
at order 6. On an RTX 4060 Ti none of the 86 kernels at orders 3 and 6 spilled
registers; the arrays sit in local memory, frames of 2,744 bytes. CUDA agreed
with the CPU (probe 5e-7, contour positions 7e-6, order-6 subdivision the same
bits). Metal agreed with the CPU within 5e-7. Metal cannot compile `tack.f64`
casts, so the lattice steps reach `_lattice_point` in the dataset's float
type.

## Considered and not done

- **A virtual mesh that is never built.** The linear filters could run on
  views that give a sub-cell's corners by arithmetic, so no refined mesh
  exists. The code builds a small linear dataset of only the flagged
  cells instead, and its memory is proportional to them. Every linear filter
  then works unchanged. Refinement is then the floor of a high-order contour's
  time; cutting sub-cells on the fly, a cell at a time, would
  skip it, and is a larger change.
- **Merging points by tolerance**, as VTK's `vtkCellGridToUnstructuredGrid`
  and ParaView's nonlinear subdivision do (every cell subdivided, points
  merged within a tolerance, discontinuous fields averaged to points).
  Numbering lattice points by entity gives one point and one value without a
  tolerance, and culling by the Bernstein bound refines only what the cut can
  reach.
- **Adaptive refinement per sub-cell.** De Casteljau halving of each
  sub-cell's Bernstein coefficients, breadth-first, keeping only children
  whose bound still holds the value, until the position error (about `D /
  |grad f|`) is within the tolerance. The work would follow the surface rather
  than the volume, and a small feature inside a cell would keep splitting.
  Neighbours at different depths put different points on their shared face,
  so the surface has T-junctions; it would be an option beside the uniform
  level, which stays crack-free. A watertight version needs 2:1 balance with
  transition cells (Transvoxel) or snapping. Not built.
- **A tolerance on the root.** Stopping when the bracket is below a fraction
  of the sub-edge would save about 0.05 seconds after the interpolant, and
  would trade exactness for it.
- **Contracting the coefficients along each sub-edge** to get its polynomial
  directly. Sampling at Chebyshev-Lobatto points gives the same polynomial
  with no code per basis or shape.
- **Typed constants for node tables.** A device class cannot index one at a
  runtime index.
- **More node families and bases.** MFEM's other node sets (open uniform,
  closed Gauss-Legendre, integrated Gauss-Lobatto) would be tables if needed.
  Gauss-point bases on simplices and wedges are resampled into equispaced
  ones when read. VTK's enriched bases, rational Bezier cells, rational
  pyramids, modal bases and an order per axis are left out; data in them is
  resampled or refused. `HDiv` and `HCurl` are separate spaces
  (`vector_spaces.py`) and do not go through these cuts.
- **A native nodal basis.** An `L2` space that kept a producer's nodes would
  read the solver's array without `from_nodal`'s conversion. It would need
  views evaluating an arbitrary nodal basis on the device, and every filter
  that reads node tables to take it. The host conversion costs one pass at
  read time; it stays until that pass matters.
- **A closed surface smaller than a sub-cell** can be missed, as in VTK and
  ParaView. A sub-cell's own bound could flag it; nothing does yet.
