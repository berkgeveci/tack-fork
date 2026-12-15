# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A partition of Fides' regular IR (a coordinate system, a cell set and fields) as a
Tack ``DataSet``: Fides' ``docs/dev/ir.md``."""

import warnings

import numpy as np

import tack

from ._tree import scalar_type, shared

#: Fides' cell shapes (``single_type``'s ``shape``) by their VTK type ids.
SHAPES = {"vertex": 1, "line": 3, "triangle": 5, "quad": 9, "tetrahedron": 10,
          "hexahedron": 12, "wedge": 13, "pyramid": 14}

#: The array VTK keeps its ghost marks in, which becomes ``data.ghosts``.
GHOSTS = "vtkGhostType"


def refuse_custom(kind, name):
    """Refuses a custom type (a name with a ``/``), as the IR asks of a consumer that
    does not know it."""
    if name is not None and "/" in name:
        raise NotImplementedError(
            f"the {kind} is of Fides' custom type {name!r}, which tack.interop.fides does "
            "not read (the fusion types are read by Viskores' importer alone)")


def coordinates(tree, start, dtype):
    """``(geometry, dims)``: the partition's points, and the grid's point dimensions
    where its coordinate system gives them (``None`` otherwise)."""
    from tack.arrays import CartesianProduct, Components, UniformCoordinates

    kind = tree.string("type")
    refuse_custom("coordinate system", kind)
    if kind == "uniform":
        dims = [int(d) for d in np.asarray(tree.value("dims")).reshape(-1)]
        origin = np.asarray(tree.value("origin"), np.float64).reshape(-1)
        spacing = np.asarray(tree.value("spacing"), np.float64).reshape(-1)
        # The origin is the whole grid's: the partition's first point is `start` on.
        first = origin + np.asarray(start, np.float64) * spacing
        return UniformCoordinates(dims, first, spacing, dtype=dtype or tack.f64), dims
    if kind == "rectilinear":
        axes = [tree.host(f"{c}_values") for c in "xyz"]
        own = tack.f32 if all(a.dtype == np.float32 for a in axes) else tack.f64
        geometry = CartesianProduct(*(a.astype(np.float64) for a in axes), dtype=dtype or own)
        return geometry, [a.size for a in axes]
    if kind == "composite":
        axes = [tree.array(f"{c}_values", dtype) for c in "xyz"]
        if len({str(a.dtype) for a in axes}) != 1:
            raise TypeError("a composite coordinate system's components are of different "
                            "types")
        return Components(*axes), None
    if kind == "array":
        values = tree.host("values")
        if values.size == 0:
            element = tack.vec(3, dtype or scalar_type(values.dtype))
            return tack.empty((0,), element, device="cpu"), None
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"points of {values.shape[-1] if values.ndim == 2 else 1} "
                             "components, not 3")
        return shared(values, tree.owner, dtype), None
    raise ValueError(f"a coordinate system of type {kind!r}")


def topology(tree, num_points, grid_dims):
    """The partition's cells as a Tack topology."""
    from tack.dataset import PolylineTopology, UnstructuredTopology
    from tack.dataset.dataset import grid_topology

    kind = tree.string("type")
    refuse_custom("cell set", kind)
    if kind == "structured":
        dims = [int(d) for d in np.asarray(tree.value("dims")).reshape(-1)]
        if grid_dims is not None and list(grid_dims) != dims:
            raise ValueError(f"a structured cell set of {dims} points on coordinates of "
                             f"{list(grid_dims)}")
        start = tree.value("start")
        offset = None if start is None else [int(s) for s in np.asarray(start).reshape(-1)]
        return grid_topology(dims, offset=offset)
    if kind == "single_type":
        from tack.dataset.topology import uniform_cells

        shape = tree.string("shape")
        if shape not in SHAPES:
            raise NotImplementedError(f"cells of shape {shape!r}")
        k = int(tree.value("verts_per_cell"))
        connectivity = tree.array("connectivity")
        id_dtype = connectivity.dtype if connectivity.dtype in (tack.i32, tack.i64) else None
        count = connectivity.shape[0] // k if k else 0
        types, offsets = uniform_cells(SHAPES[shape], count, id_dtype or tack.i64, k)
        return UnstructuredTopology(types, offsets, connectivity, num_points=num_points,
                                    id_dtype=id_dtype)
    if kind == "explicit":
        return _explicit(tree, num_points, PolylineTopology, UnstructuredTopology)
    if kind == "polydata":
        return _polydata(tree, num_points)
    if kind == "cell_blocks":
        raise NotImplementedError("finite-element partitions (cell blocks) are not read yet")
    raise ValueError(f"a cell set of type {kind!r}")


def _id_type(connectivity):
    """The id type cells keep their offsets in: their connectivity's, so it is shared."""
    return connectivity.dtype if connectivity.dtype in (np.int32, np.int64) else np.int64


def _explicit(tree, num_points, PolylineTopology, UnstructuredTopology):
    from tack.arrays import ConstantArray
    from tack.dataset.shapes import _BY_ID
    from tack.interop.vtk import _small_polygons_as_shapes

    counts = tree.host("number_of_vertices")
    connectivity = tree.host("connectivity")
    ids = _id_type(connectivity)
    offsets = np.zeros(counts.size + 1, ids)              # Fides keeps counts: a scan
    np.cumsum(counts, out=offsets[1:])
    if offsets[-1] != connectivity.size:
        raise ValueError(f"explicit cells of {int(offsets[-1])} points in all, a "
                         f"connectivity of {connectivity.size}")
    if tree.has("cell_types/constant"):
        value = int(tree.value("cell_types/value"))
        types, present = ConstantArray(value, counts.size, dtype=tack.u8), {value}
    else:
        host = tree.host("cell_types")
        types, present = host, set(np.unique(host).tolist())
    unknown = sorted(present - set(_BY_ID) - {4, 7})
    if unknown:
        raise NotImplementedError(f"VTK cell types {unknown} are not shapes Tack has")
    connectivity = shared(connectivity, tree.owner)
    offsets = tack.array(offsets)
    id_dtype = scalar_type(ids)
    if 4 in present:
        if not present <= {3, 4}:
            raise ValueError("cells with polylines (VTK type 4) may hold only lines and "
                             "polylines")
        return PolylineTopology(offsets, connectivity, num_points=num_points, id_dtype=id_dtype)
    if isinstance(types, np.ndarray):
        types = shared(types.astype(np.uint8, copy=False), tree.owner)
        if 7 in present:
            types = _small_polygons_as_shapes(types, offsets)
    elif 7 in present:
        types = _small_polygons_as_shapes(tack.array(np.full(counts.size, 7, np.uint8)), offsets)
    return UnstructuredTopology(types, offsets, connectivity, num_points=num_points,
                                id_dtype=id_dtype)


#: Polydata's kinds of cells, in VTK's order of its cells.
_KINDS = ("verts", "lines", "polys", "strips")


def _polydata(tree, num_points):
    """Polydata's cells as ``vtk_to_dataset`` reads a ``vtkPolyData``'s: in VTK's cell
    order, a polygon of three or four points a triangle or a quad, each strip as its
    triangles and each poly vertex as its vertices. One kind of cell keeps its
    offsets and connectivity; several are gathered into one copy. Returns the
    topology, and the cell each cell of it comes from (``None`` where they are the
    same cells), for the cell fields."""
    from tack.arrays import ConstantArray
    from tack.dataset import PolylineTopology, UnstructuredTopology
    from tack.interop.vtk import _small_polygons_as_shapes, _strip_triangles

    kinds = [(k, tree[k]) for k in _KINDS if tree.has(k)]
    kinds = [(k, cells, cells.host("offsets")) for k, cells in kinds]
    kinds = [(k, cells, offsets) for k, cells, offsets in kinds if offsets.size > 1]
    if not kinds:
        return UnstructuredTopology([], [0], [], num_points=num_points), None
    if len(kinds) == 1:
        kind, cells, offsets = kinds[0]
        sizes = np.diff(offsets)
        if kind == "lines":
            connectivity = cells.host("connectivity")
            ids = scalar_type(_id_type(connectivity))
            return PolylineTopology(shared(offsets.astype(_id_type(connectivity), copy=False),
                                           tree.owner),
                                    shared(connectivity, tree.owner), num_points=num_points,
                                    id_dtype=ids), None
        if kind == "polys" or (kind == "verts" and (sizes == 1).all()):
            connectivity = cells.host("connectivity")
            ids = _id_type(connectivity)
            offsets_t = shared(offsets.astype(ids, copy=False), tree.owner)
            if kind == "verts":
                types = ConstantArray(1, sizes.size, dtype=tack.u8)
            else:
                types = _small_polygons_as_shapes(tack.array(np.full(sizes.size, 7, np.uint8)),
                                                  offsets_t)
            return UnstructuredTopology(types, offsets_t, shared(connectivity, tree.owner),
                                        num_points=num_points, id_dtype=scalar_type(ids)), None
    types, sizes, members, sources = [], [], [], []
    first = 0
    for kind, cells, offsets in kinds:
        offsets = offsets.astype(np.int64)
        connectivity = cells.host("connectivity").astype(np.int64)
        n = offsets.size - 1
        size = np.diff(offsets)
        if kind == "verts":
            types.append(np.ones(connectivity.size, np.uint8))
            sizes.append(np.ones(connectivity.size, np.int64))
            members.append(connectivity)
            sources.append(first + np.repeat(np.arange(n), size))
        elif kind == "strips":
            rows, strip = _strip_triangles(offsets, connectivity)
            types.append(np.full(len(rows), 5, np.uint8))
            sizes.append(np.full(len(rows), 3, np.int64))
            members.append(rows.reshape(-1))
            sources.append(first + strip)
        else:
            if kind == "lines" and (size != 2).any():
                raise NotImplementedError("polylines beside polydata's other kinds of cells")
            types.append(np.select([size == 3, size == 4], [5, 9], 7).astype(np.uint8)
                         if kind == "polys" else np.full(n, 3, np.uint8))
            sizes.append(size)
            members.append(connectivity)
            sources.append(first + np.arange(n))
        first += n
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(sizes))]).astype(np.int64)
    source = np.concatenate(sources)
    topology = UnstructuredTopology(tack.array(np.concatenate(types)), tack.array(offsets),
                                    tack.array(np.concatenate(members)), num_points=num_points,
                                    id_dtype=tack.i64)
    return topology, (None if source.size == first and (source == np.arange(first)).all()
                      else source)


def fields(tree, topology, dtype, cell_source=None):
    """``(fields, ghosts, left_out)``: the partition's fields as Tack fields by name
    (``(name, space)`` for a cell field that shares a point field's name), its ghost
    marks, and the names of the whole-dataset fields left out."""
    from tack.dataset import H1, Constant, Field
    from tack.dataset.ghosts import Ghosts

    out, marks, left_out = {}, {}, []
    for field in tree.children("fields"):
        name = field.string("name")
        association = field.string("association")
        if field.has("custom"):
            refuse_custom(f"field {name!r}", field.string("custom/type"))
        if field.has("components"):
            raise NotImplementedError(f"field {name!r} keeps its components apart (SOA), "
                                      "which the IR reserves for later")
        if association == "whole_dataset":
            left_out.append(name)
            continue
        if association == "cell_set":
            association = "cells"
        if association not in ("points", "cells"):
            raise ValueError(f"field {name!r} of association {association!r}")
        if name == GHOSTS:
            values = field.host("values").reshape(-1)
            if association == "cells" and cell_source is not None:
                values = values[cell_source]
            marks[association] = shared(np.ascontiguousarray(values, np.uint8), field.owner)
            continue
        if association == "cells" and cell_source is not None:
            values = shared(np.ascontiguousarray(field.host("values")[cell_source]), None, dtype)
        else:
            values = field.array("values", dtype)
        space = H1(topology) if association == "points" else Constant(topology)
        key = name if name not in out else (name, space)
        out[key] = Field(space, values)
    ghosts = Ghosts(**marks) if marks else None
    return out, ghosts, left_out


def to_dataset(tree, dtype):
    """``(dataset, left_out)``: one partition of the regular IR as a Tack ``DataSet``,
    and the names of the whole-dataset fields it left out."""
    from tack.dataset import DataSet
    from tack.dataset.ghosts import hidden_by_points

    cell_set = tree["cell_set"]
    start = cell_set.value("start")
    start = [0, 0, 0] if start is None else list(np.asarray(start).reshape(-1))
    geometry, grid_dims = coordinates(tree["coordinate_system"], start, dtype)
    num_points = tack.arrays.size_of(geometry)
    shape = topology(cell_set, num_points, grid_dims)
    shape, source = shape if isinstance(shape, tuple) else (shape, None)
    named, ghosts, left_out = fields(tree, shape, dtype, source)
    ghosts = hidden_by_points(shape, ghosts)
    geometry_dtype = dtype or tack.arrays.dtype_of(geometry)
    return DataSet(shape, geometry, fields=named, dtype=geometry_dtype, ghosts=ghosts), left_out


def warn_left_out(names):
    """Warns of whole-dataset fields left out, naming them."""
    if names:
        warnings.warn(f"whole-dataset fields (VTK's field data) {sorted(set(names))} are left "
                      "out: Tack's datasets have no place for them yet (issue #677)",
                      stacklevel=3)
