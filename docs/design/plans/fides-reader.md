# Reading Fides data

**Status: in progress.** No issue yet, 2026-12-15.

## Summary

[Fides](https://gitlab.kitware.com/vtk/fides) reads simulation data (ADIOS2 files
and streams, in-memory Conduit nodes) through a JSON data model, and gives it to
its consumers as an intermediate representation (the IR): a Conduit tree of
items, partitions, coordinates, cells and fields, whose arrays are the data's
own buffers. VTK's `vtkFidesReader` turns the IR into VTK datasets; Viskores has
an importer of its own.

Fides is getting a finite-element data model whose IR is in Tack's terms: cells
in blocks of one shape, fields in spaces (`H1`, `L2`, `Constant`) of an order and
a named basis, dof tables, sets, and arrays that may be implicit (counting,
constant, views of other arrays). VTK cannot hold most of it, so its reader can
only refuse it or lose it.

This plan makes Tack a Fides consumer, in two stages:

1. **`tack.interop.fides`**: Fides' IR into Tack datasets, for every kind of
   data the IR carries, regular and finite-element alike. Python and Tack only,
   no VTK.
2. **A VTK reader on it**: a Python VTK algorithm that reads any Fides data
   model and gives native VTK datasets where VTK can hold the data, and Tack's
   own pipeline data object where it cannot. With Tack installed, it can stand
   in for `vtkFidesReader`.

Both stages share one conversion: the VTK reader converts through
`tack.interop.fides`, never from the IR by itself.

## What exists today

- **Fides' Python bindings** (`fides`, built from Fides' `python/`):
  `fides.Reader(data_model, input_type, stream_steps, params, comm)`, with
  `read_metadata`, `read(selections)` (steps, blocks, fields, groups, datasets),
  `prepare_next_step`, `set_data_source_path` / `_node`, and `custom_types`.
  `read` gives a `fides.Data`, whose `node` is the IR and whose
  `array(path)` / `materialize(path)` give NumPy arrays that keep the IR's
  buffers alive. Not on PyPI yet; prototype wheels exist (`fides-io`,
  `fides-io-mpi`).
- **The IR** is described by Fides' `docs/dev/ir.md` (regular data, custom
  types, cell grids, the assembly) and `docs/dev/finite-element.md` (the
  finite-element model, its sets and array descriptors). The regular IR is on
  Fides' master; the finite-element model is a prototype on a branch.
- **A prototype of stage 1's finite-element half** (branch
  `proto/fides-fe-ir`, on the old `tack-vis` layout, 5 commits): `to_datasets(ir)`
  for `cell_blocks` partitions, with `UnstructuredTopology.from_cell_blocks` and
  `tack.dataset.cell_blocks.cell_block_values`. Its tests show integrals and
  contours equal to those of the same mesh built the usual way, every block's
  rows and values the producer's memory.
- **`tack.interop.vtk.vtk_to_dataset`**, the model for stage 1's regular half:
  an image's points as `UniformCoordinates`, a rectilinear grid's as a
  `CartesianProduct`, point data as `H1` fields, cell data as `Constant` fields,
  `vtkGhostType` as ghost marks, VTK's implicit arrays kept implicit, a
  partitioned dataset as a `PartitionedDataSet` and a collection as a `dict`.
- **Tack's pipeline data object** (`vtkTackFEData`, since renamed `vtkTackMeshData`, on
  `vtkPythonDataObject`),
  on `interop/paraview-fe-data`, unmerged. Stage 2 needs it.

## Stage 1: `tack.interop.fides`

### The conversion

| IR | Tack |
|---|---|
| one item | a `PartitionedDataSet` of its partitions |
| several items | a `dict` of them by item name, as `vtk_to_dataset` gives a collection (D5) |
| `coordinate_system/type: uniform` | `UniformCoordinates` from `dims`, `spacing` and the global `origin`; the partition's place from `cell_set/start` |
| `rectilinear` | `CartesianProduct` of the three axes |
| `composite` (components apart) | `Components` of the three, without a copy |
| `array` | the points, a `vec3` array over the IR's buffer |
| `cell_set/type: structured` | `StructuredTopology` of `dims`, its start `start` |
| `single_type` | `UnstructuredTopology`, every cell of one shape (`uniform_cells`), the connectivity shared |
| `explicit` | `UnstructuredTopology` of `cell_types`, offsets from `number_of_vertices` (a scan: copied), the connectivity shared; constant `cell_types` as a `ConstantArray` |
| `polydata` | `PolylineTopology`, `PolygonalTopology` or `UnstructuredTopology`, as `vtk_to_dataset` reads a `vtkPolyData` (its helpers shared) |
| `cell_set/type: cell_blocks` | `UnstructuredTopology.from_cell_blocks`, each block's rows shared |
| a field of `points` | an `H1` field (order 1) |
| a field of `cells` | a `Constant` field |
| a field named `vtkGhostType` | `data.ghosts`, not a field (D6) |
| a field in a space (`H1`, `L2`, `constant`, `points`, `cells`) | a field of that space, order, basis and dof table; per-block values as one array without a copy (`cell_block_values`) |
| `geometry` (finite element) | `data.geometry`, a field as any other |
| ghosts, global ids (finite element) | `data.ghosts`, `data.global_ids` |
| sets (finite element) | `data.sets` |
| an array descriptor | Tack's implicit array of that kind (D4) |
| a field's `units` (finite element) | the field's unit |
| the step's time | `data.time` |

What is refused, with an error that names it:

- **Custom types** (`fides/xgc`, `fides/gtc`, `fides/gx`, any name with a `/`),
  as the IR requires of a consumer that does not know one. They are found
  before anything is read (`custom_types`).
- **`cell_grid` partitions.** The finite-element model replaces them. Until it
  does, such a file is read by VTK's reader and `vtk_to_dataset` (which reads a
  `vtkCellGrid`).
- **SOA fields** (`fields/[k]/components`), reserved by the IR and not written
  by anyone yet.
- **A `nodal` basis given by its nodes**, until Tack resamples one into its own
  bases (the prototype refuses it too).

### API

```python
from tack.interop import fides as tf

data = tf.read("model.json", sources={"mesh": "run.bp"})        # the first step
with tf.Reader("model.json", sources={"mesh": "run.bp"}) as reader:
    reader.steps, reader.times, reader.fields                    # from read_metadata
    data = reader.read(step=3, fields=["pressure"])
    for data in reader:                                          # streaming: step after step
        ...
data = tf.to_dataset(ir)                                         # an IR already read (fides.Data)
```

- `Reader` holds a `fides.Reader`: a data model (file, string, or a BP file's
  own attributes), its sources by name (paths, or Conduit nodes), the engine
  parameters, and a `world`, whose communicator goes to Fides.
- `read` gives what `vtk_to_dataset` gives for the same data: a
  `PartitionedDataSet`, or a `dict` of them for several items.
- `to_dataset` converts an IR that the caller read: `fides.Data`, or a
  `conduit.Node` in its layout.

### Memory

Every array is the IR's own buffer, read-only, kept alive by the Tack array that
holds it, as the prototype does. What is copied, each listed in the docstring:
explicit cells' offsets (Fides keeps counts), cells' ghost marks when blocks
have their own, an order per cell, and an `H1` field's dof tables (Tack keeps
one table). Arrays are on the host; a `device=` moves the dataset after reading,
as `vtk_to_dataset`'s does.

### Decisions

- **D1. Where it lives.** `tack.interop.fides` in tack-dataset, beside
  `tack.interop.mfem`, with `fides` an optional dependency (a `fides` extra once
  the bindings are on PyPI), imported when first used. *Recommended.* The
  alternative, a module in Fides' Python package, would make Fides depend on
  Tack.
- **D2. One module for all of the IR.** The regular IR is read by this module,
  not left to `vtkFidesReader` and `vtk_to_dataset`. *Recommended:* stage 2's
  reader must read every file without VTK's reader, and a Python user without
  VTK gets every Fides file.
- **D3. Shared, not copied.** As in "Memory" above. *Recommended.*
- **D4. Implicit stays implicit.** Fides' implicit forms (uniform and
  rectilinear points, constant cell types, single-type cells) and the
  finite-element model's array descriptors become Tack's implicit arrays:
  `soa` as `Components`, `constant` a `ConstantArray`, `counting` a
  `CountingArray`, `uniform` `UniformCoordinates`, `cartesian` a
  `CartesianProduct`, `view` a `View`, `strided` `Strided`, `permutation` a
  `Permutation`, `concatenate` `Concatenate`. A view's base
  shared by several slots stays one array. `fides.Data.materialize` is the
  fallback for anything without a counterpart. *Recommended.*
- **D5. Several items.** A `dict` by item name, as `vtk_to_dataset` gives a
  `vtkPartitionedDataSetCollection`, items without a name `"item<i>"`. The
  IR's assembly (a tree over the names) is given as `reader.assembly`, a
  nested `dict`, not in the result. *Recommended*, because a `dict` is what
  Tack's filters already take. The alternative, a collection type with an
  assembly, is a change to `tack.dataset` of its own.
- **D6. Ghosts and global ids in the regular IR.** The regular IR has no slot
  for them (reserved). A point or cell field named `vtkGhostType` becomes the
  ghost marks, as `vtk_to_dataset` reads them; global ids stay a field, since
  their name is not fixed. *Recommended*, until the IR has the slots.
- **D7. Whole-dataset fields** (`association: whole_dataset`, VTK's field
  data). Tack's datasets have no place for them yet:
  [#677](https://github.com/Kitware/tack/issues/677) adds one, for 1.1.
  *Decided (2026-12-15):* until then they are left out, with a warning naming
  them; `fields=` that names one is an error. Once #677 lands the reader fills
  the new place, and stage 2's native outputs carry them as field data.

## Stage 2: the VTK reader

A Python VTK algorithm, `tack.interop.vtk.fides_reader.TackFidesReader`, in tack-dataset with the
other wrappers, and so in the ParaView plugin.

- It reads through stage 1's `Reader`, and gives VTK's pipeline what
  `vtkFidesReader` gives it: `TIME_STEPS` and `TIME_RANGE`, the fields to
  choose from, the pieces of `UPDATE_PIECE_NUMBER` (Fides' block selection),
  VTK's global controller's communicator as its `world`.
- **D8. What it gives.** *Decided (2026-12-15), as it came out:* the data
  model says. A regular model gives VTK's data (a `vtkPartitionedDataSet`, or a
  `vtkPartitionedDataSetCollection` for `datasets[]`, each dataset named); a
  finite-element model gives a `vtkTackMeshData`, whatever its orders. This is
  the rule Tack's wrappers came to follow meanwhile ("Tack's data in, Tack's data
  out": a filter's output is of its input's kind), so a reader's output is what a
  filter of it gives; `FromMeshData` makes VTK cells. The recommendation above it
  (VTK's data where nothing is above order 1) would have made the output's type
  depend on the data, not known before reading it. Several datasets give a
  collection, each dataset of its own kind: a finite-element one a partitioned
  dataset of one `vtkTackMeshData`, which the wrappers run on as on one alone.
- **D9. Native output through Tack.** Native VTK datasets are made from Tack's
  by `dataset_to_vtk(copy=False)`. *Measured (2026-12-15):* points, fields and
  explicit cells' connectivity are Fides' memory in VTK's arrays, and uniform
  points a `vtkImageData`. Cells of one shape had their connectivity copied (an
  implicit offsets array beside a stored connectivity took the copying path);
  `dataset_to_vtk` now shares an int64 connectivity beside VTK's affine
  offsets.
- **D10. The output's type** is the data model's, read from its JSON without
  reading any data (`is_finite_element`: a `finite_element` top-level key or
  `datasets[]` entry, as Fides reads it). A BP file's own data model is never a
  finite-element one: Fides' writer does not write cell blocks.
- **Streams** are read as `vtkFidesReader` reads them: `StreamSteps`, then
  `PrepareNextStep` and an update a step, `GetNextStepStatus` saying whether
  there was one (`OK`, `NotReady`, `EndOfStream`); no time steps.
- `vtkFidesReader` stays: VTK and ParaView without Python or without Tack, and
  C++ applications, still need it. Where both are present, ParaView asks which
  reader to use; the Tack reader's `CanReadFile` claims only what it reads.

`vtkTackFEData` became `vtkTackMeshData` (`tack.interop.vtk.mesh_data`), on VTK
master's `vtkPythonDataObject`; the reader is `tack.interop.vtk.fides_reader`.

## Pull requests

1. This plan.
2. `tack.interop.fides`, regular IR: uniform, rectilinear and explicit points;
   structured, single-type, explicit and polydata cells; point and cell fields;
   ghosts, time, several items. Tests against Fides' own test files (ADIOS2)
   and Conduit nodes made in the test.
3. Finite-element IR: the prototype brought to tack-dataset
   (`from_cell_blocks`, `cell_block_values`), then sets, ghosts and global ids,
   and array descriptors.
4. The VTK reader (with `vtkTackMeshData` brought from `interop/python-data-object`);
   its ParaView plugin entry later, with the plugin.

CI: the Fides tests skip without the `fides` module, as the VTK tests skip
without `vtk`, until the bindings are on PyPI; until then they run where Fides is
built.

## Not in this plan

- Writing: Tack datasets to Fides' IR, then to ADIOS2 (`fides.Writer` and
  `fides.IR` exist). A plan of its own once reading is done.
- The fusion types (XGC, GTC, GX), which only Viskores' importer reads.
- Data on devices: Fides reads to the host.
