# AMR hierarchies and octrees

Adaptive mesh refinement (AMR) puts fine cells where a simulation needs
them and coarse cells elsewhere. Codes do it in two ways. Block-structured
codes such as AMReX, Chombo and Enzo cover regions with finer boxes, level
after level. Tree-based codes such as RAMSES, and the CEA codes ParaView
reads as HyperTreeGrids, split single cells into children wherever more
resolution is needed. Tack holds the first as an `AMRDataSet` and the second
as an `OctreeDataSet`. This page explains both: how each is described, what
Tack checks when you make one, and how ghost marks make every region count
once. After reading it you can build either from a code's output and know
which of its values a reduction counts. It assumes
[Data in pieces](pieces.md), whose ghost marks both use.

## Two ways to refine

| | `AMRDataSet` (block-structured) | `OctreeDataSet` (tree-based) |
|---|---|---|
| refines | boxes of cells, by a ratio per level | single cells, into 2 along each axis |
| holds | levels, each a `PartitionedDataSet` of structured boxes | a grid of root cells and every node of its trees |
| a fine region | a finer box over coarse cells | a node's children |
| the covered coarse data | marked `REFINEDCELL` and `REFINEDPOINT` | the node marked `REFINEDCELL` |
| fields | any, on each box | cell data, one value per node |
| VTK | `vtkOverlappingAMR` | `vtkHyperTreeGrid` |

```mermaid
flowchart TD
    A[AMRDataSet] --> L0[Level 0: PartitionedDataSet of boxes]
    A --> L1[Level 1: finer boxes]
    L0 --> C[Coarse cells under fine boxes: REFINEDCELL]
    O[OctreeDataSet] --> R[Root grid: one tree per cell]
    R --> N[Nodes: tree, level, Morton key]
    N --> P[Refined nodes: REFINEDCELL]
    N --> F[Leaves: the finest regions]
    F -. leaves .-> D[DataSet of voxels]
```

In both, a coarse value that a finer one covers stays stored and valid, but
is *superseded*: a reduction over the whole leaves it out. That is the one
rule to remember, and the ghost marks carry it.

## Block-structured AMR

An `AMRDataSet` is a list of levels. Each level is a `PartitionedDataSet`
of boxes, or a plain list of datasets, and each box is a dataset with a
`StructuredTopology`. `ratios[l]` is how much finer level `l + 1` is than
level `l`: one whole number, or one per axis.

<!-- tack-check: amr-build -->
```python
import tack
import tack.dataset as td
from tack.dataset import Ghosts

tack.set_default_device("cpu")


def box(lo, cells, spacing):
    """An image box of ``cells`` cells whose first cell is at index ``lo`` of its level."""
    corner = tuple(i * spacing for i in lo)
    image = td.uniform_grid(tuple(n + 1 for n in cells), origin=corner, spacing=(spacing,) * 2)
    return td.DataSet(td.StructuredTopology(tuple(n + 1 for n in cells), offset=lo),
                      image.geometry.values)


# Two 4 x 8 boxes at level 0, and one box at level 1 across their seam, twice as fine.
amr = td.AMRDataSet([[box((0, 0), (4, 8), 1.0), box((4, 0), (4, 8), 1.0)],
                     [box((4, 4), (8, 8), 0.5)]], ratios=[2])
print(amr)

found = []
for level, piece in amr:                  # this rank's boxes, coarsest level first
    cells, points = piece.ghosts.cells.numpy(), piece.ghosts.points.numpy()
    found.append((level, int((cells & Ghosts.REFINEDCELL != 0).sum()),
                  int((points & Ghosts.REFINEDPOINT != 0).sum()),
                  int((points & Ghosts.DUPLICATEPOINT != 0).sum())))
    print(f"level {found[-1][0]}: {found[-1][1]} refined cells, {found[-1][2]} refined "
          f"points, {found[-1][3]} points a sibling owns")
assert found == [(0, 8, 15, 0), (0, 8, 15, 9), (1, 0, 0, 0)]
```

The fine box covers four by four coarse cells, half in each coarse box, so
each coarse box has 8 refined cells. The 15 refined points in each are the
points of those cells, the edge of the refined region included. The second
coarse box shares its left column of 9 points with the first, which owns
them.

### The hierarchy lives in index space

A box is placed in its level by cell indices alone. Its topology's `offset`
is the index of its first cell in the level, and its point dimensions give
its extent. Level 1's box above starts at cell `(4, 4)` of level 1, which is
cell `(2, 2)` of level 0. Because the hierarchy needs nothing but indices, a
box's geometry can be an image, a rectilinear grid or a curvilinear grid.
`domain` is level 0's index box, `(lo, hi)` with `hi` exclusive; by default
it is the bounding box of level 0's boxes.

The values Tack makes for a hierarchy live in one array per device, levels
in order, and each box's field is a view of its rows (`array[i:j]`): the
ghost marks, the fields `vtk_to_dataset` copies from a `vtkOverlappingAMR`,
and the boxes `ghost_cells` grows. A write through one box lands in that
array, and a filter such as `statistics` reduces each level as one array
rather than box by box. `vtk_to_dataset(..., copy=False)` still shares VTK's
arrays box by box.

Tack checks the hierarchy when it is made, and refuses:

- boxes of one level that overlap;
- a fine box that, coarsened by the ratio, is not inside its coarser level's
  boxes (*proper nesting*);
- image boxes of one level that do not share one spacing, one origin and one
  orientation, which is VTK's model (rectilinear and curvilinear boxes have no
  such constraint);
- boxes that already have ghost cells.

### Each region once

Making the hierarchy computes each box's ghost marks:

- `REFINEDCELL` on each cell a finer box covers.
- `REFINEDPOINT` on each point at whose location a finer level has a point,
  the edge of the refined region included. VTK has no such point bit; Tack
  adds it.
- `DUPLICATEPOINT` on each point two sibling boxes share, owned by the
  lower-numbered box.

So every region and every location belongs to exactly one box, at the
finest level that holds it. Reductions over the hierarchy count each once.
Filters leave refined cells out of what they make. The boxes the hierarchy
holds are copies of those you gave, with these marks, sharing their topology,
geometry and fields.

### Filters over every box at once

`amr.box_set()` is the hierarchy's boxes as one `DataSet`, over a
`BoxSetTopology`: every box's cells and points end to end, in the hierarchy's
order, with the fields and marks joined, so refined cells are masked as they
are in each box. Positions are implicit, each box's from its image. Any filter
runs over it as over any dataset, every box in one launch.

```python
data = amr.box_set()                     # image boxes, 2D or 3D
kept = td.threshold(amr, "density", 0.5, 2.0)   # over the box set, one dataset
speed = td.magnitude(amr, "velocity")           # a field on the box set's points
```

Some filters take the hierarchy itself, over its box set, each checked to give
what it gives box by box:

- **Fields an entity:** `magnitude`, `dot`, `cross`, `log_values`,
  `implicit_values`, `point_elevation`, `values_at_centers`, `cell_centers`,
  `cell_geometry`, `cell_quality`, `project`, `gradients`, `flow_quantities`.
  Each gives a field on the box set, which `amr.with_field` puts on the boxes.
- **Finite differences:** `finite_differences` of point or cell data, orders 2, 4
  and 6, first and second derivatives, over the box set grown by `order // 2`
  ghost cells (`amr.box_set(layers=n)`, the hierarchy's ghost layer as one box
  set), so the stencils cross box faces instead of turning one-sided there: each
  box's points as the box grown by `ghost_cells` gives them.
- **Integrals:** `integrate`, each region counted once, at its finest level (the
  box set masks refined cells); over MPI ranks the ranks' sums added.
- **New geometry:** `threshold`, `contour`, `slice`, `slice_plane`, `clip`,
  `isovolume`, `extract_surface`, `extract_geometry`, `extract_points`,
  `extract_cells` (by the box set's cell ids), `tetrahedralize`, `subdivide`,
  `mask`, `mask_points`. Each gives one dataset (one a rank over MPI), with each cell's
  level on request (`level_field=True`).
  - `extract_surface` of a 3D hierarchy is its boundary: the faces whose cell
    beyond is in no box of their level or a coarser one, not those between sibling
    boxes or around refined regions; `each_box=True` gives every box's own surface.
  - `tetrahedralize` splits each box's hexahedra in 5 by their parity in the box's
    level, as each box alone splits them.
  - `subdivide` cuts each box as it is alone and joins the results, box after box.
  - `mask` and `mask_points` take every n-th cell or point of the box set, its
    boxes' end to end (of each rank's set, over MPI), not every n-th of each box.

`statistics`, `entropy`, `probe`, `voxelize`, `streamlines`, `advect`,
`ghost_cells`, `update_ghosts` and `average_down` their own way. Any other
filter refuses a hierarchy, by its name: run it on `amr.box_set()`, on each box
(`for level, box in amr`), or on a level (`amr.levels[k]`). On AMR-Wind's
183M cells over 15,598 boxes, on the CPU, a threshold takes 0.43 s over the box
set against 13.6 s box by box, and on Metal 0.85 s against 86 s.

A filter that makes a field over the box set gives that field, as it does on
any dataset; `amr.with_field(name, field)` puts it on the boxes, each box's
share a view of the field's one array, nothing copied:

```python
amr = amr.with_field("speed", td.magnitude(amr, "velocity"))
```

A contour needs values on points, and an AMR code's fields are on cells:
`project` takes them there, each point the mean of its box's cells around it,
found by index rather than through point links. The target space is a space's
class (or a space of the box set):

```python
amr = amr.with_field("vorticity_p", td.project(amr, "mag_vorticity", td.H1))
surface = td.contour(amr, "vorticity_p", 0.5)
```

A point's cells are found in its level, across box faces: a cell outside the
point's own box is read in the sibling box of the same level that holds it,
found by the level's bins of boxes, so boxes that share a point give it one
value and a contour has no seams along box faces. Where every cell around a
point lies in its level, the value is what a ghost layer (`ghost_cells(amr, 1)`)
and a projection of each grown box give, bit for bit, without copying the
siblings' cells. At a coarse-fine face only the level's own cells count, the
mean of those there; the surfaces of two levels do not meet there (crack-free
contours across levels are a separate plan). Over MPI ranks, a sibling on
another rank is read through a halo one cell deep, received in one exchange a
call, and the result is one process's.

Derivatives build on that: a cell field goes to the points across box faces,
then `gradients` at the cells and `flow_quantities` give, say, the vorticity of
an AMR code's velocity, with no seams between sibling boxes:

```python
amr = amr.with_field("u", td.project(amr, "velocity", td.H1))
amr = amr.with_field("grad_u", td.gradients(amr, "u"))
vorticity = td.flow_quantities(amr, "grad_u").vorticity
```

`gradients` of a cell field itself is refused (it is zero in each cell).
Gradients at the points of a hierarchy's point data, in 2D and 3D, read across
box faces as projection does: a point's cells are found in its level, and a
sibling's cell gives its gradient at the point as the sibling computes it, so
boxes sharing a point give it one gradient. Inside a box it is box by box's, bit
for bit; where every cell around a point is in its level, a ghost layer's.

`contour` and `slice` stack each group of same-shaped boxes into one
structured grid, the layers of cells between boxes hidden, so flying edges runs
on it as on one image; a slice leaves out the boxes its plane cannot cut. Each
box's surface is what box by box gives, its points its own (no point is merged
between boxes, and a point field's contour still cracks between levels). On
AMR-Wind, a contour of the vorticity (projected to points) takes 1.0 s over the
box set against 21 s box by box, with the same 21.8M triangles, and a slice
through the middle 0.14 s against 15.5 s.

A filter that makes new geometry gives one dataset, with no box structure.
`level_field=True` gives each of its cells the level it came from, as a cell
field `level`, and `level=k` takes one level's boxes alone (its refined cells
still left out):

```python
surface = td.threshold(amr, "density", 0.5, 2.0, level_field=True)
finest = td.threshold(amr, "density", 0.5, 2.0, level=amr.num_levels - 1)
```

To compare a coarse level with the finer data, `amr.box_set(level=k,
refined=True)` takes the level's boxes with the cells a finer level covers
unmasked, as the level's own; any filter runs over it as over a dataset:

```python
coarse = td.threshold(amr.box_set(["density"], level=0, refined=True),
                      "density", 0.5, 2.0)
```

Over MPI ranks, a rank's box set holds its own boxes; `threshold` gives a
`PartitionedDataSet` of one dataset a rank.

Over MPI ranks, each rank passes its own boxes of each level and a `world`
(see [Blocks and worlds](../communication/blocks-and-worlds.md)). The
hierarchy gathers every rank's box extents when it is made, so the marks are
right across ranks. `amr.boxes(level)` gives the index boxes of a level on
every rank, each as its `(lo, hi)` cell indices.

`vtk_to_dataset` reads a `vtkOverlappingAMR`, and `dataset_to_vtk` writes one
back for images and rectilinear boxes. A hierarchy with curvilinear boxes
goes to VTK as a `vtkPartitionedDataSetCollection` with one partitioned
dataset per level. `td.amr_gaussian_pulse` makes VTK's Gaussian-pulse test
hierarchy. In a VTK pipeline, Tack's AMR filters take a `vtkOverlappingAMR`
whole (see [VTK](../visualization/vtk.md)).

## Tree-based AMR

An `OctreeDataSet` holds a grid of trees. The *roots* are an image or a
rectilinear grid, 2D or 3D, and each of its cells is the root of one tree.
A node splits into 2 along each axis: 8 children in 3D, 4 in 2D.

Tack stores the trees as a *linear octree*, a form suited to GPUs. Every
node is three numbers: its tree, its level (0 at the root), and its *Morton
key*, its integer coordinates within the tree at its level interleaved bit
by bit, x in the lowest bit. A child's key is its parent's key shifted left
by the dimension, plus the child's index, x fastest. Tack sorts the nodes so
that each subtree is one contiguous run, parents before their children. A
node is a leaf when the next node is not its child. Positions and sizes are
computed from the keys and the roots; nothing about position is stored.

<!-- tack-check: octree-build -->
```python
import numpy as np

import tack
import tack.dataset as td

tack.set_default_device("cpu")

# Two root cells side by side. The first is refined once, and its last child
# (child 7, at the far corner) is refined again.
roots = td.uniform_grid((3, 2, 2))
tree = [0] + [0] * 8 + [0] * 8 + [1]
level = [0] + [1] * 8 + [2] * 8 + [0]
key = [0] + list(range(8)) + [(7 << 3) | child for child in range(8)] + [0]
octree = td.OctreeDataSet(roots, tree, level, key,
                          fields={"level": np.array(level, np.float32)})
print(octree)                             # 2 trees, 18 nodes, 16 leaves

leaf = octree.is_leaf
assert leaf.sum() == 16 and octree.finest == 2
assert np.isclose(octree.measures()[leaf].sum(), 2.0)    # the leaves fill both roots

leaves = octree.leaves()                  # the leaves as a mesh of voxels
print(leaves.num_cells, "cells,", leaves.num_points, "points")
assert leaves.num_cells == 16 and leaves.num_points == 27 + 19 + 4
```

The leaves tile the two unit cubes, so their volumes sum to 2. The nodes
that are not leaves, the first root and its seventh child, are marked
`REFINEDCELL`. So reductions count each region once, over the leaves.

### Values on every node

An octree holds cell data, one value per node, refined nodes included, as
the codes store them. `fields` maps names to one value per node in the
order you give the nodes; Tack sorts them with the nodes. `mask=`, one value
per node, hides the nodes where it is nonzero (`HIDDENCELL`). `units=` gives
the fields' units, and the spatial unit is the roots'.

Codes often write only cells, not the tree.
`OctreeDataSet.from_cells(roots, level, position, fields)` takes each cell's
level and a position inside it, as a RAMSES reader or yt gives them, over a
grid of root cells. It adds the ancestors no cell gives, with NaN values.

### Leaves as a mesh

`octree.leaves()` is the leaves as an unstructured `DataSet` of voxels, or
pixels in 2D, with every field as cell data. Cell `c` is the `c`-th leaf in
the nodes' order, and hidden leaves are marked `HIDDENCELL`. Corners that
coincide are one point, so the cells are connected. A corner that lies on a
finer neighbour's face stays where it is, a *hanging* point, as the tree has
it. Every filter that reads cell data works on the leaves.

Over MPI ranks, each rank holds whole trees, and `world=` says where the
others are. `vtk_to_dataset` reads a `vtkHyperTreeGrid` with branching
factor 2, and `dataset_to_vtk` writes one back, a mask as hidden cells.

## Counting and weighting

Both kinds of data count a region once, but their cells differ in size. An
octree's leaves differ in volume by a factor of 8 a level, and so do an AMR
hierarchy's levels by the cube of the ratio. A plain mean over the cells
weighs a tiny cell as much as a huge one. A volume-weighted mean answers a
different question, and a density's volume-weighted sum is a mass. The
reductions take `weights=` for this; [Reduce](../visualization/reduce.md)
shows them.

## Details

### What the marks leave out

| Mark | Set on | Kept? | Counted by reductions? |
|---|---|---|---|
| `REFINEDCELL` | coarse AMR cells under a finer box; octree nodes with children | yes, valid data | no |
| `REFINEDPOINT` | coarse AMR points where a finer level has a point | yes, valid data | no |
| `DUPLICATEPOINT` | AMR points a lower-numbered sibling also holds | yes | no |
| `HIDDENCELL` | masked octree nodes; cells whose data is not valid | yes | no, and filters skip them |

`Ghosts.MASKED_CELLS` (hidden and refined) is what filters that make cells
leave out. `Ghosts.SKIPPED_CELLS` and `Ghosts.SKIPPED_POINTS` are what
reductions leave out.

### Limits

AMR: contours across levels are not joined crack-free, and periodic
domains, tagging, regridding and conservative interpolation are not part of
Tack. Octrees: point data, coarse values computed from the leaves (what
HyperTreeGrid calls `EvaluateCoarse`) and contours on the dual grid are not
there yet.

## Where to go next

- [Adaptive data](../visualization/adaptive-data.md) grows AMR boxes by ghost
  cells, averages fine levels down, and probes and resamples both kinds.
- [Data in pieces](pieces.md) explains the ghost marks and owners these
  hierarchies build on.
- [VTK](../visualization/vtk.md) converts `vtkOverlappingAMR` and
  `vtkHyperTreeGrid` both ways.
